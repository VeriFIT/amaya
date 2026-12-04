#include <chrono>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sylvan.h>
#include <sylvan_mtbdd.h>
#include "../include/base.hpp"
#include "../include/bit_set.hpp"
#include "../include/custom_leaf.hpp"
#include "../include/operations.hpp"

/*
The bit sets used as the pad-closure frontier are indexed by the state number, shifted by the
smallest state present (`Bit_Set::state_bias` - see `Bit_Set::add_state`), so a generation has to be
sized by the *span* of state numbers present (max - min + 1), not by how many states there are. NFA
states are arbitrary signed 64-bit values - e.g. a state built directly from a linear inequality's
RHS is frequently negative - so the bias is what lets `state / 64` stay a non-negative index into the
bit set at all, rather than invoking undefined behaviour (a shift by a huge/negative amount) the
moment a negative state number shows up.
*/
u64 count_bits_needed_to_index_states(NFA* nfa) {
    if (nfa->states.empty()) return 0;
    return static_cast<u64>(*nfa->states.rbegin() - *nfa->states.begin()) + 1;
}


NFA do_pad_closure_using_bit_sets(NFA* nfa, Bit_Set::Block_Arena_Allocator* allocator) {
    if (nfa->states.empty()) return *nfa;

    Interrupt_Guard interrupt_guard;

    g_pad_closure_stats.calls += 1;
    g_pad_closure_stats.states_seen += nfa->states.size();
    auto pad_stats_frontier_start = std::chrono::steady_clock::now();

    LACE_ME;
    using namespace sylvan;

    Pad_Closure_Info2 pad_closure_info = {};
    g_pad_closure_info = &pad_closure_info;

    allocator->start_new_generation(count_bits_needed_to_index_states(nfa), *nfa->states.begin());

    Bit_Set::Bit_Set* initial_frontier = allocator->alloc();
    for (s64 state : nfa->final_states) {
        initial_frontier->add_state(state);
    }

    sylvan::MTBDD frontier = Bit_Set_Leaf::make_bit_set_leaf(initial_frontier);

    sylvan::mtbdd_ref(frontier);

    g_pad_closure_info->final_states_bits = initial_frontier;

    // Whether a state belongs to the frontier matters only for the states that have a transition into it.
    // States without incoming transitions (typically the initial state, whose transitions also carry the
    // Bool tracks) are therefore left out of the fixpoint, which keeps those tracks out of the frontier MTBDD.
    std::unordered_map<State, std::vector<State>> predecessors;
    for (auto& [origin, state_mtbdd]: nfa->transitions) {
        for (State successor : nfa->get_state_post(origin)) predecessors[successor].push_back(origin);
    }
    auto has_incoming_transitions = [&predecessors](State state) { return predecessors.count(state) > 0; };

    // Worklist fixpoint: a state can enter the frontier (for some symbol) only after one of its successors
    // did, so a state is (re)applied only when the application of one of its successors changed the frontier.
    std::deque<State> worklist;
    std::unordered_set<State> states_in_worklist;
    for (State final_state : nfa->final_states) {
        auto predecessors_it = predecessors.find(final_state);
        if (predecessors_it == predecessors.end()) continue;
        for (State predecessor : predecessors_it->second) {
            if (has_incoming_transitions(predecessor) && states_in_worklist.insert(predecessor).second) {
                worklist.push_back(predecessor);
            }
        }
    }

    g_pad_closure_stats.frontier_passes += 1;
    while (!worklist.empty()) {
        AMAYA_CHECK_INTERRUPT();

        State origin = worklist.front();
        worklist.pop_front();
        states_in_worklist.erase(origin);

        g_pad_closure_stats.frontier_applies += 1;
        MTBDD extended_frontier = mtbdd_applyp(nfa->transitions.at(origin),
                                               frontier,
                                               origin,
                                               TASK(build_pad_closure_bit_set_fronier_op),
                                               AMAYA_EXTEND_FRONTIER_OP_ID);
        if (extended_frontier == frontier) continue;

        sylvan::mtbdd_ref(extended_frontier);
        sylvan::mtbdd_deref(frontier);
        frontier = extended_frontier;

        auto predecessors_it = predecessors.find(origin);
        if (predecessors_it == predecessors.end()) continue;
        for (State predecessor : predecessors_it->second) {
            if (has_incoming_transitions(predecessor) && states_in_worklist.insert(predecessor).second) {
                worklist.push_back(predecessor);
            }
        }
    }

    g_pad_closure_stats.frontier_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_frontier_start).count();
    auto pad_stats_augment_start = std::chrono::steady_clock::now();

    State new_final_state = *nfa->states.rbegin() + 1;
    g_pad_closure_info->new_final_state = new_final_state;

    NFA new_nfa = *nfa;

    const u64 current_pad_closure_id = get_next_operation_id();

    bool was_any_transition_added = false;
    for (auto& [state, state_transition_mtbdd]: nfa->transitions) {
        // A state left out of the fixpoint is added to the frontier here, for its own augmentation only:
        // add_pad_transitions_bit_set_op adds pad transitions only from origins that are in the frontier.
        MTBDD frontier_for_state = frontier;
        sylvan::mtbdd_ref(frontier_for_state);
        if (!has_incoming_transitions(state)) {
            MTBDD extended_frontier = mtbdd_applyp(state_transition_mtbdd,
                                                   frontier,
                                                   state,
                                                   TASK(build_pad_closure_bit_set_fronier_op),
                                                   AMAYA_EXTEND_FRONTIER_OP_ID);
            sylvan::mtbdd_ref(extended_frontier);
            sylvan::mtbdd_deref(frontier_for_state);
            frontier_for_state = extended_frontier;
        }

        g_pad_closure_stats.augment_applies += 1;
        MTBDD new_transitions_mtbdd = mtbdd_applyp(state_transition_mtbdd,
                                                   frontier_for_state,
                                                   static_cast<u64>(state),
                                                   TASK(add_pad_transitions_bit_set_op),
                                                   current_pad_closure_id);
        sylvan::mtbdd_deref(frontier_for_state);

        // Increase the ref counter regardless of whether the automaton has been modified
        // to maintain the invariant that any automaton resulting from an operation should
        // have all of its mtbdds referenced. Therefore, an input automaton from Python
        // will have all its MTBDDs ref'd, the output automaton will have its MTBDD's ref'd
        // separetely, and thus python GC will correctly decrement ref counts for both automatons.
        sylvan::mtbdd_ref(new_transitions_mtbdd);
        new_nfa.transitions[state] = new_transitions_mtbdd;

        if (new_transitions_mtbdd != state_transition_mtbdd) {
            was_any_transition_added = true;
        }
    }

    if (was_any_transition_added) {
        new_nfa.states.insert(new_final_state);
        new_nfa.final_states.insert(new_final_state);
        PRINT_DEBUG("Added a new final state " << new_final_state << " during pad closue.");
    }


    g_pad_closure_stats.augment_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_augment_start).count();

    allocator->dealloc(initial_frontier);

    sylvan::mtbdd_deref(frontier); // -frontier
    return new_nfa;
}
