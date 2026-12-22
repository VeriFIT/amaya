from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

from amaya import libamaya
from amaya import logger
from amaya.alphabet import (
    LSBF_Alphabet,
    LSBF_AlphabetSymbol,
)
from amaya.automatons import (
    AutomatonType,
    NFA,
)
from amaya.config import (
    solver_config,
    SolutionDomain
)
from amaya.mtbdd_transitions import (
    MTBDDTransitionFn,
)
from amaya.relations_structures import Var
from amaya.visualization import AutomatonVisRepresentation


def prepare_taut_symbol_for_vars(alphabet: LSBF_Alphabet, bool_vars: Set[Var], track_val_if_bool: int) -> Tuple[int|str, ...]:
    symbol: List[int|str] = []
    for var in alphabet.all_vars:
        if var in bool_vars:
            track_symbol = 1
        else:
            track_symbol = '*'
        symbol.append(track_symbol)
    return tuple(symbol)


@dataclass
class MTBDD_NFA(NFA):
    fast_prunining_enabled = False

    alphabet:       LSBF_Alphabet
    automaton_type: AutomatonType = AutomatonType.NFA
    transition_fn:  MTBDDTransitionFn = field(init=False)

    states:         range = range(0)
    """ The states 0, ..., state_count - 1 (`struct NFA` in mtbdd-backend/include/base.hpp numbers states the same way). """
    initial_states: Set[int] = field(default_factory=set)
    final_states:   Set[int] = field(default_factory=set)
    used_variables: List[Var] = field(default_factory=list)
    applied_operations_info: List[str] = field(default_factory=list)
    state_labels:   Dict[int, Any] = field(default_factory=dict)
    extra_info:     Dict[Any, Any] = field(default_factory=dict)

    trapstate: Optional[int] = None

    def __post_init__(self):
        if not isinstance(self.states, range) or self.states.start != 0 or self.states.step != 1:
            raise TypeError(f'MTBDD_NFA states are range(state_count), got {self.states!r}')
        self.transition_fn = MTBDDTransitionFn([var.id for var in self.alphabet.all_vars])

    @property
    def state_count(self) -> int:
        return len(self.states)

    def add_state(self, state: int):
        """ Extend the states to 0, ..., `state`; states below `state` that are not added explicitly have no transitions. """
        if state < 0:
            raise ValueError(f'MTBDD_NFA states are non-negative integers, got {state}')
        if state >= len(self.states):
            self.states = range(state + 1)

    def add_final_state(self, state: int):
        self.final_states.add(state)

    def add_initial_state(self, state: int):
        self.initial_states.add(state)

    def update_transition_fn(self,
                             source: int,
                             symbol: LSBF_AlphabetSymbol,
                             dest: int):
        self.transition_fn.insert_transition(source, symbol, dest)

    def get_state_post(self, state: int) -> List[int]:
        assert state in self.states, 'Cannot retrieve post of a non automaton state'
        return self.transition_fn.get_state_post(state)

    def rename_vars(self, renaming: Dict[Var, Var]) -> None:
        """
        Rename this automaton's tracks (MTBDD variables) according to `renaming` (vars with no
        entry keep their id). Must be order-preserving - see `MTBDDTransitionFn.rename_vars`/
        `libamaya.rename_vars` for what that means and what happens if it is violated.
        """
        id_renaming = {old_var.id: new_var.id for old_var, new_var in renaming.items()}
        self.transition_fn.rename_vars(id_renaming)
        self.used_variables = sorted(renaming.get(var, var) for var in self.used_variables)

    def union(self, other: MTBDD_NFA) -> MTBDD_NFA:
        logger.debug('Entering MTBDD NFA union procedure.')
        # The states of `other` are shifted by the state count of `self`, so that the states of the union are
        # 0, ..., len(self.states) + len(other.states) - 1. `other` is not modified.
        other_state_offset = len(self.states)
        if self._debug_state_rename is not None:
            for state in self.states:
                self._debug_state_rename(id(self), state, state)
        if other._debug_state_rename is not None:
            for state in other.states:
                other._debug_state_rename(id(other), state, state + other_state_offset)

        self.transition_fn = MTBDDTransitionFn.union_of(self.transition_fn, other.transition_fn,
                                                        mtfn1_state_offset=other_state_offset)

        self.states = range(other_state_offset + len(other.states))
        # New sets, so that an automaton sharing a set with `self` is not modified.
        self.final_states = self.final_states | {state + other_state_offset for state in other.final_states}
        self.initial_states = self.initial_states | {state + other_state_offset for state in other.initial_states}

        self.applied_operations_info += ['union']
        self.used_variables = sorted(set(self.used_variables + other.used_variables))

        self.automaton_type = AutomatonType.NFA

        logger.debug('Exiting MTBDD NFA union procedure.')
        return self

    def intersection(self, other: MTBDD_NFA, metastate_map: Optional[Dict[int, Tuple[int, int]]] = None):
        logger.info('Performing intersection of two automata of size %d and %d', len(self.states), len(other.states))
        result = MTBDDTransitionFn.compute_nfa_intersection(self, other)
        # The product of two DFAs has one initial state and at most one successor per state and symbol;
        # it is complete whenever both operands are complete.
        if (self.automaton_type & AutomatonType.DFA) and (other.automaton_type & AutomatonType.DFA):
            result.automaton_type = AutomatonType.DFA
        logger.info('Intersection done: result size=%d, left operand size: %d , right operand size: %d', len(result.states), len(self.states), len(other.states))
        return result

    def perform_pad_closure(self):
        if solver_config.backend.use_bit_set_pad_closure:
            result = MTBDDTransitionFn.do_pad_closure_using_bit_sets(self)
        else:
            result = MTBDDTransitionFn.do_pad_closure(self)
        if len(result.states) > len(self.states):  # Was a new final state added?
            self.states = result.states
            self.final_states = result.final_states
            self.transition_fn = result.transition_fn


    def determinize(self) -> MTBDD_NFA:
        # @Todo: Before simplification, this method previously called: mtbdd union, mtbdd rename, get leaves.
        #        Check whether any of these API calls can be removed.
        logger.debug('Performing MTBDD NFA determinization. Automaton size: #states=%d', len(self.states))
        if solver_config.backend.prune_macrostates_by_simulation:
            dfa = MTBDDTransitionFn.determinize_pruned_by_simulation(self, solver_config.backend.simulation_max_states)
        else:
            dfa = MTBDDTransitionFn.determinize(self)
        logger.debug('MTBDD NFA determinization done. Results size: #states=%d', len(dfa.states))
        return dfa

    def complement(self) -> MTBDD_NFA:
        """
        Modifies the automaton instance to accept the complement of the language.

        Returns reference to self, no new automaton is created.
        """

        # dfa = self.determinize()
        assert self.automaton_type & AutomatonType.DFA

        result = MTBDD_NFA(
            alphabet=self.alphabet,
            state_semantics=self.state_semantics,
            automaton_type=self.automaton_type,
            initial_states=set(self.initial_states),
            final_states={state for state in self.states if state not in self.final_states},
            states=self.states,
            used_variables=list(self.used_variables),
            applied_operations_info=list(self.applied_operations_info),
        )
        result.transition_fn = self.transition_fn.copy()
        result.applied_operations_info += ['complement']

        return result

    def do_projection(self, var: Var, skip_pad_closure: bool = False):
        logger.info(f'Performing MTBDD NFA projection on variable: {var}. Currently employed variables: {self.used_variables}')

        self.transition_fn.project_variable_away(var)

        logger.debug(f'Variable projected away, proceeding to padding closure. Should skip pad closure?: {skip_pad_closure}')
        if not skip_pad_closure:
            self.perform_pad_closure()
            logger.debug('Padding closure done.')
        else:
            logger.debug('Skipping padding closure.')

        if self.used_variables and var in self.used_variables:
            self.used_variables.remove(var)

        if not self.used_variables:
            logger.info('After the projection there are no more variables used by the MTBDD NFA - performing reduction to a trivial automaton.')
            model = self.find_model()
            logger.info(f'Does the automaton have a model? model={model}')

            if model is None:
                logger.info('Returning trivial rejecting automaton.')
                return MTBDD_NFA.trivial_nonaccepting(self.alphabet)
            else:
                logger.info('Returning trivial accepting automaton.')
                return MTBDD_NFA.trivial_accepting(self.alphabet)

        self.applied_operations_info.append('projection')
        self.automaton_type = AutomatonType.NFA
        return self

    @staticmethod
    def trivial_nonaccepting(alphabet: LSBF_Alphabet) -> MTBDD_NFA:
        """
        Creates an MTBDD NFA with an empty language.

        Params:
            alphabet - The LSBF alphabet for the created automaton.
        Returns:
            The created automaton.
        """
        nfa = MTBDD_NFA(alphabet, AutomatonType.DFA | AutomatonType.TRIVIAL)
        nfa.add_state(0)
        nfa.add_initial_state(0)
        universal_symbol = tuple(['*'] * len(alphabet.all_vars))
        nfa.update_transition_fn(0, universal_symbol, 0)
        nfa.used_variables = []
        return nfa

    @staticmethod
    def trivial_accepting(alphabet: LSBF_Alphabet) -> MTBDD_NFA:
        """
        Create a new MTBDD NFA with universal lanugage.

        Params:
            alphabet - The LSBF alphabet for the created automaton.
        Returns:
            The created automaton.
        """
        nfa = MTBDD_NFA.trivial_nonaccepting(alphabet)
        nfa.add_final_state(0)  # Just toggle the finality of the rejecting state
        return nfa

    def find_model(self) -> Tuple[LSBF_AlphabetSymbol] | None:
        """
        Check whether the language of this automaton is empty and return the found model if not.

        Returns:
            A tuple containing the model (word over alphabet) and a list of states that would be traversed or
            None, if the automaton has empty language.
        """
        # The search runs in C++ (`mtbdd-backend/src/base.cpp:NFA::find_model`), with the exploration
        # order of `_find_model_in_python`, which is kept as the reference implementation.
        transitions_container = self.transition_fn._nfa
        transitions_container.state_count = max(transitions_container.state_count, len(self.states))
        return transitions_container.find_model(
            list(self.initial_states), self.final_states,
            solver_config.solution_domain == SolutionDomain.NATURALS)

    def _find_model_in_python(self) -> Tuple[LSBF_AlphabetSymbol] | None:
        """ Reference implementation of `find_model`, issuing one backend call per explored state. """
        Word = Tuple[LSBF_AlphabetSymbol, ...]
        states_with_word_to_explore: List[Tuple[int, Word]] = [(q0, tuple()) for q0 in self.initial_states]
        states_to_explore = set(self.initial_states)  # To prevent having the same state waiting to be explored multiple times
        visited_states: Set[int] = set()

        while states_with_word_to_explore:
            state, word = states_with_word_to_explore.pop(-1)

            states_to_explore.remove(state)
            if word or solver_config.solution_domain == SolutionDomain.NATURALS:
                visited_states.add(state)

            dest_state_symbol_pairs = self.transition_fn.get_state_post_with_some_symbol(state)

            for dest_state, transition_symbol in dest_state_symbol_pairs:
                # We can skip the state if it already is explored, or if it is waiting to be explored,
                # since it would not be waiting if it was accepting
                if dest_state in visited_states or dest_state in states_to_explore:
                    continue

                dest_word = word + (transition_symbol,)

                if dest_state in self.final_states:
                    if solver_config.solution_domain != SolutionDomain.INTEGERS or dest_word:
                        return dest_word

                states_with_word_to_explore.append((dest_state, dest_word))
                states_to_explore.add(dest_state)
        return None

    def get_visualization_representation(self) -> AutomatonVisRepresentation:
        """Returns a structure carrying all necessary information to visualize this automaton."""
        # Most of the information is already present, the only thing remaining
        # is to collect the transition function stored within the mtbdds.
        def replace_dont_care_bits_with_star(symbol):
            new_symbol = list(symbol)
            for i, bit in enumerate(symbol):
                if bit == 2:
                    new_symbol[i] = '*'
            return tuple(new_symbol)

        transitions: Dict[Tuple[int, int], List] = defaultdict(list)
        for compressed_transition in self.transition_fn.iter_compressed():
            origin, compressed_symbol, dest = compressed_transition
            compressed_vis_symbol = replace_dont_care_bits_with_star(compressed_symbol)
            transitions[(origin, dest)].append(compressed_vis_symbol)

        vis_transitions = []  # Visualization transitions
        for state_pair, transition_symbols in transitions.items():
            vis_transitions.append((state_pair[0], transition_symbols, state_pair[1]))
        return AutomatonVisRepresentation(
            initial_states=set(self.initial_states),
            final_states=set(self.final_states),
            states=set(self.states),
            state_semantics=None,
            transitions=vis_transitions,
            variable_names=tuple(str(var) for var in self.alphabet.all_vars),
            variable_ids=tuple(var.id for var in self.used_variables),
        )

    def remove_nonfinishing_states(self):
        """
        Remove states from which there is no reachable accepting state. The remaining states are renumbered to
        0, ..., n - 1 in their order (`NFA::remove_states` in mtbdd-backend/src/base.cpp).
        """
        logger.debug('Removing automaton nonfinishing states.')
        from amaya.mtbdd_transitions import _snapshot_pynfa

        mtbdd_transition_fn: MTBDDTransitionFn = self.transition_fn  # type: ignore
        adjacency_matrix = mtbdd_transition_fn.build_automaton_adjacency_matrix(self.initial_states)

        logger.debug('Adjacency matrix built from the MTBDD transition FN, reversing.')

        reversed_adjacency_matrix: Dict[int, Set[int]] = defaultdict(set)
        for origin_state in adjacency_matrix:
            for destination_state in adjacency_matrix[origin_state]:
                reversed_adjacency_matrix[destination_state].add(origin_state)

        logger.debug('Reversed adjacency matrix built, identifying states that do not lead to an accepting state.')

        work_queue = list(self.final_states)  # The final states themselves can always reach themselves
        work_set = set(work_queue)
        states_reaching_accepting_state: Set[int] = set()
        while work_queue:
            current_state = work_queue.pop(-1)
            logger.debug(f'Nonfinishing states removal: The number of states in the work queue: {len(work_queue)}')
            work_set.remove(current_state)
            states_reaching_accepting_state.add(current_state)

            # Take the PRE of current state and add it to the work queue
            for pre_state in reversed_adjacency_matrix[current_state]:
                # Note that if there is a self loop on current state it will
                # not be added as it already is in the processed states set
                if pre_state not in states_reaching_accepting_state and pre_state not in work_set:
                    work_queue.append(pre_state)
                    work_set.add(pre_state)

        states_removed = [state for state in self.states if state not in states_reaching_accepting_state]

        logger.debug(f'Removed {len(states_removed)} out of {len(self.states)}.')
        pynfa = _snapshot_pynfa(self)
        new_state_of_old_state = pynfa.remove_states(states_removed)
        self.transition_fn._nfa = pynfa
        self.states = range(pynfa.state_count)
        # Initial states from which no final state is reachable are removed; keep the set of initial states a subset
        # of `self.states`.
        self.initial_states = {new_state_of_old_state[state] for state in self.initial_states
                               if new_state_of_old_state[state] >= 0}
        self.final_states = {new_state_of_old_state[state] for state in self.final_states}

        if not states_reaching_accepting_state:
            # In case the language of the automaton is empty keep at least 1 nonaccepting state so that functions
            # generating unique states by taking max(self.states) will not crash
            self.states = range(1)
            pynfa.state_count = 1

    def minimize_hopcroft(self) -> MTBDD_NFA:
        """Minimize the underlying automaton using hopcroft's minimization algorithm."""
        assert bool(self.automaton_type & AutomatonType.DFA)
        return MTBDDTransitionFn.minimize_hopcroft(self)

    @staticmethod
    def mk_tautology_automaton(alphabet: LSBF_Alphabet, bool_vars: Set[Var]) -> MTBDD_NFA:
        symbol = prepare_taut_symbol_for_vars(alphabet, bool_vars, track_val_if_bool=1)
        nfa = MTBDD_NFA(alphabet, state_semantics=None, automaton_type=AutomatonType.NFA)
        nfa.add_state(0)
        nfa.add_state(1)
        nfa.add_initial_state(0)
        nfa.add_final_state(1)
        nfa.update_transition_fn(0, symbol, 1)
        nfa.used_variables = list(sorted(bool_vars))
        return nfa

    @staticmethod
    def mk_contradiction_automaton(alphabet: LSBF_Alphabet, bool_vars: Set[Var]) -> MTBDD_NFA:
        symbol = prepare_taut_symbol_for_vars(alphabet, bool_vars, track_val_if_bool=0)
        nfa = MTBDD_NFA(alphabet, state_semantics=None, automaton_type=AutomatonType.NFA)
        nfa.add_state(0)
        nfa.add_state(1)
        nfa.add_initial_state(0)
        nfa.add_final_state(1)
        nfa.update_transition_fn(0, symbol, 1)
        nfa.used_variables = list(sorted(bool_vars))
        return nfa
