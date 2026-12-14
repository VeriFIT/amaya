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

NFA do_pad_closure_using_bit_sets(NFA* nfa, Bit_Set::Block_Arena_Allocator* allocator) {
    if (nfa->state_count() == 0) return *nfa;

    Interrupt_Guard interrupt_guard;

    g_pad_closure_stats.calls += 1;
    g_pad_closure_stats.states_seen += nfa->state_count();
    auto pad_stats_frontier_start = std::chrono::steady_clock::now();

    LACE_ME;
    using namespace sylvan;

    Pad_Closure_Info2 pad_closure_info = {};
    g_pad_closure_info = &pad_closure_info;

    // The frontier bit sets are indexed by the state number.
    allocator->start_new_generation(nfa->state_count());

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
    std::vector<std::vector<State>> predecessors_of_state(nfa->state_count());
    for (State origin = 0; origin < static_cast<State>(nfa->state_count()); origin++) {
        if (nfa->transitions[origin] == mtbdd_false) continue;
        for (State successor : nfa->get_state_post(origin)) predecessors_of_state[successor].push_back(origin);
    }
    auto has_incoming_transitions = [&predecessors_of_state](State state) { return !predecessors_of_state[state].empty(); };

    // Worklist fixpoint: a state can enter the frontier (for some symbol) only after one of its successors
    // did, so a state is (re)applied only when the application of one of its successors changed the frontier.
    std::deque<State> worklist;
    std::vector<bool> is_state_in_worklist(nfa->state_count(), false);
    auto push_predecessors_into_worklist = [&](State state) {
        for (State predecessor : predecessors_of_state[state]) {
            if (has_incoming_transitions(predecessor) && !is_state_in_worklist[predecessor]) {
                is_state_in_worklist[predecessor] = true;
                worklist.push_back(predecessor);
            }
        }
    };
    for (State final_state : nfa->final_states) push_predecessors_into_worklist(final_state);

    g_pad_closure_stats.frontier_passes += 1;
    while (!worklist.empty()) {
        AMAYA_CHECK_INTERRUPT();

        State origin = worklist.front();
        worklist.pop_front();
        is_state_in_worklist[origin] = false;

        g_pad_closure_stats.frontier_applies += 1;
        MTBDD extended_frontier = mtbdd_applyp(nfa->transitions[origin],
                                               frontier,
                                               origin,
                                               TASK(build_pad_closure_bit_set_fronier_op),
                                               AMAYA_EXTEND_FRONTIER_OP_ID);
        if (extended_frontier == frontier) continue;

        sylvan::mtbdd_ref(extended_frontier);
        sylvan::mtbdd_deref(frontier);
        frontier = extended_frontier;

        push_predecessors_into_worklist(origin);
    }

    g_pad_closure_stats.frontier_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_frontier_start).count();
    auto pad_stats_augment_start = std::chrono::steady_clock::now();

    State new_final_state = static_cast<State>(nfa->state_count());
    g_pad_closure_info->new_final_state = new_final_state;

    NFA new_nfa = *nfa;

    const u64 current_pad_closure_id = get_next_operation_id();

    bool was_any_transition_added = false;
    for (State state = 0; state < static_cast<State>(nfa->state_count()); state++) {
        MTBDD state_transition_mtbdd = nfa->transitions[state];
        if (state_transition_mtbdd == mtbdd_false) continue;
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
        new_nfa.add_state();
        new_nfa.final_states.insert(new_final_state);
        PRINT_DEBUG("Added a new final state " << new_final_state << " during pad closue.");
    }


    g_pad_closure_stats.augment_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_augment_start).count();

    allocator->dealloc(initial_frontier);

    sylvan::mtbdd_deref(frontier); // -frontier
    return new_nfa;
}
