import pytest
import typing as _t

from amaya.alphabet import LSBF_Alphabet
from amaya.automatons import AutomatonType
from amaya.mtbdd_automatons import MTBDD_NFA
from amaya.relations_structures import Var

alphabet = LSBF_Alphabet.from_vars([Var(1), Var(2), Var(3)])


@pytest.fixture
def colliding_nfas() -> _t.Tuple[MTBDD_NFA, MTBDD_NFA]:
    nfa1 = MTBDD_NFA(alphabet, AutomatonType.NFA)
    nfa2 = MTBDD_NFA(alphabet, AutomatonType.NFA)

    # Both have the transition:
    # 0 ---S---> {1,2}
    nfa1.add_state(0)
    nfa1.add_state(1)
    nfa1.add_state(2)
    nfa2.add_state(0)
    nfa2.add_state(1)
    nfa2.add_state(2)

    nfa1.update_transition_fn(0, (0, 0, 0), 1)
    nfa1.update_transition_fn(0, (0, 0, 0), 2)

    nfa2.update_transition_fn(0, (0, 0, 0), 1)
    nfa2.update_transition_fn(0, (0, 0, 0), 2)
    return (nfa1, nfa2)


def test_union_shifts_states_of_second_operand(colliding_nfas: _t.Tuple[MTBDD_NFA, MTBDD_NFA]):
    nfa1, nfa2 = colliding_nfas
    nfa2_transitions_before_union = list(nfa2.transition_fn.iter())

    union = nfa1.union(nfa2)
    union_transitions = list(union.transition_fn.iter())

    assert len(union_transitions) == 4
    assert (0, (0, 0, 0), 1) in union_transitions
    assert (0, (0, 0, 0), 2) in union_transitions
    assert (3, (0, 0, 0), 4) in union_transitions
    assert (3, (0, 0, 0), 5) in union_transitions

    # The second operand is not modified by the union.
    assert list(nfa2.transition_fn.iter()) == nfa2_transitions_before_union
    assert list(nfa2.states) == [0, 1, 2]
