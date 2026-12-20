#include "../include/base.hpp"
#include "../include/custom_leaf.hpp"
#include "../include/operations.hpp"
#include "../include/sylvan-extra.h"

#include <lace.h>
#include <sylvan.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <limits>
#include <set>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <sstream>
#include <string>

using sylvan::MTBDD;

Pad_Closure_Stats g_pad_closure_stats;

namespace {
    struct Pad_Closure_Stats_Reporter {
        ~Pad_Closure_Stats_Reporter() {
            if (getenv("AMAYA_PAD_STATS") == nullptr) return;
            const Pad_Closure_Stats& s = g_pad_closure_stats;
            std::cerr << "PAD_STATS calls=" << s.calls
                      << " states_total=" << s.states_seen
                      << " frontier_passes=" << s.frontier_passes
                      << " frontier_applies=" << s.frontier_applies
                      << " augment_applies=" << s.augment_applies
                      << " frontier_s=" << s.frontier_seconds
                      << " augment_s=" << s.augment_seconds << std::endl;
        }
    };
    Pad_Closure_Stats_Reporter g_pad_closure_stats_reporter;
}

Transition_Destination_Set::Transition_Destination_Set(const Transition_Destination_Set& other) {
    // @Note: Copy is called when a new leaf is created
    this->destination_set = std::vector<State>(other.destination_set);
}

Transition_Destination_Set::Transition_Destination_Set(std::vector<State>& destination_set) {
    // @Cleanup: Check whether is is even called as it does a copy of the destination set,
    //           and thus it is essentially the same as the copy constructor
    this->destination_set = destination_set;
}

void Transition_Destination_Set::print_dest_states() {
    int cnt = 1;
    std::cout << "{";
    for (auto state : this->destination_set)
    {
        std::cout << state;
        if (cnt < this->destination_set.size())
        {
            std::cout << ", ";
        }
        ++cnt;
    }
    std::cout << "}" << std::endl;
}

void Transition_Destination_Set::insert_sorted(State state) {
    this->destination_set.push_back(state);
}

void Transition_Destination_Set::insert(State state) {
    this->destination_set.push_back(state);
}

void Transition_Destination_Set::sort() {
    std::sort(this->destination_set.begin(), this->destination_set.end());
}

bool Transition_Destination_Set::contains(State state) const {
    return std::binary_search(this->destination_set.begin(), this->destination_set.end(), state);
}

void unpack_dont_care_bits_in_mtbdd_path(
        uint8_t* mtbdd_path,
        const uint64_t path_size,
        std::vector<struct Transition>& unpacked_transitions,
        uint64_t symbol_index_to_start_at,
        const State origin,
        const State destination)
{
    // Find first don't-care symbol
    uint64_t first_dont_care_symbol_index = 0;
    bool dont_care_symbol_found = false;
    for (uint64_t i = symbol_index_to_start_at; i < path_size; ++i) {
        if (mtbdd_path[i] == 2) {
            dont_care_symbol_found = true;
            first_dont_care_symbol_index = i;
        }
    }

    if (dont_care_symbol_found) {
        uint8_t path_with_dont_care_bit_interpreted[path_size];
        for (uint64_t i = 0; i < path_size; i++) path_with_dont_care_bit_interpreted[i] = mtbdd_path[i];

        // Case split - interpret the don't care bit by setting first bit = 0, and then bit = 1
        path_with_dont_care_bit_interpreted[first_dont_care_symbol_index] = 0;
        unpack_dont_care_bits_in_mtbdd_path(path_with_dont_care_bit_interpreted, path_size, unpacked_transitions, first_dont_care_symbol_index+1, origin, destination);

        path_with_dont_care_bit_interpreted[first_dont_care_symbol_index] = 1;
        unpack_dont_care_bits_in_mtbdd_path(path_with_dont_care_bit_interpreted, path_size, unpacked_transitions, first_dont_care_symbol_index+1, origin, destination);
    } else {
        // The mtbdd_path does not contain any don't care bits, we can emit a transition
        std::vector<u8> symbol(path_size);
        for (uint64_t i = 0; i < path_size; i++) symbol[i] = mtbdd_path[i];

        Transition transition = {.from = origin, .to = destination, .symbol = symbol};
        unpacked_transitions.push_back(transition);
    }
}


std::vector<Transition> unpack_mtbdd_symbolic(sylvan::MTBDD bdd, State origin_state, sylvan::BDDSET support_vars, u64 support_size) {
    std::vector<Transition> transitions;
    u8 raw_symbol[support_size];

    MTBDD leaf = sylvan::mtbdd_enum_first(bdd, support_vars, raw_symbol, NULL);
    while (leaf != sylvan::mtbdd_false) {
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(leaf));

        for (auto& dest_state: leaf_contents->destination_set) {

            std::vector<u8> symbol(support_size);
            for (u64 i = 0; i < support_size; i++) symbol[i] = raw_symbol[i];

            Transition transition = {.from = origin_state, .to = dest_state, .symbol = symbol};
            transitions.push_back(transition);
        }

        leaf = sylvan::mtbdd_enum_next(bdd, support_vars, raw_symbol, NULL);
    }

    return transitions;
}


std::vector<Transition> NFA::get_symbolic_transitions_for_state(State state) const {
    std::vector<Transition> symbolic_transitions;

    auto state_mtbdd_it = transitions.find(state);
    if (state_mtbdd_it == transitions.end()) {
        return {};
    }

    auto mtbdd = state_mtbdd_it->second;

    auto transitions = unpack_mtbdd_symbolic(mtbdd, state, this->vars, this->var_count);
    return transitions;
}

std::vector<Transition> NFA::get_symbolic_transitions() const {
    std::vector<Transition> transitions;
    for (auto state: states) {
        auto state_transitions = this->get_symbolic_transitions_for_state(state);
        for (auto t : state_transitions)
            transitions.push_back(t);
    }
    return transitions;
}

void NFA::add_transition(State from, State to, const u64 symbol, const u64 quantified_bits_mask) {
    u8 rich_symbol[var_count];

    for (u64 bit_i = 0u; bit_i < var_count; bit_i++) {
        u64 current_bit = (1ull << bit_i);
        bool dont_care = (current_bit & quantified_bits_mask) > 0;
        u8 care_val = (symbol & current_bit) > 0;

        rich_symbol[bit_i] = dont_care ? 2 : care_val;
    }

    add_transition(from, to, rich_symbol);
}

void NFA::add_transition(State from, State to, std::vector<u8>&& symbol) {
    add_transition(from, to, symbol.data());
}

void NFA::add_transition(State from, State to, u8* rich_symbol) {
    Transition_Destination_Set leaf_contents({to});
    sylvan::MTBDD leaf = make_set_leaf(&leaf_contents);

    sylvan::MTBDD transition_mtbdd = sylvan::mtbdd_cube(this->vars, rich_symbol, leaf);

    LACE_ME;
    auto [present_key_val_it, was_inserted] = transitions.emplace(from, transition_mtbdd);
    if (was_inserted) {
        sylvan::mtbdd_ref(transition_mtbdd);
    } else {
        auto existing_transitions = present_key_val_it->second;

        using namespace sylvan; // Pull the entire sylvan namespace because mtbdd_applyp is a macro
        // transition_mtbdd is not referenced by anyone; protect it, as applyp may trigger a garbage collection.
        sylvan::mtbdd_refs_push(transition_mtbdd);
        sylvan::MTBDD updated_mtbdd = mtbdd_applyp(existing_transitions, transition_mtbdd, 0u, TASK(transitions_union_op), AMAYA_UNION_OP_ID);
        sylvan::mtbdd_refs_pop(1);

        sylvan::mtbdd_deref(existing_transitions);
        sylvan::mtbdd_ref(updated_mtbdd);

        transitions[from] = updated_mtbdd;
    }
}

void NFA::add_universal_transition(State from, State to) {
    u64 all_bits_dont_care_mask = static_cast<u64>(-1);
    add_transition(from, to, 0, all_bits_dont_care_mask);
}


std::vector<Transition> nfa_unpack_transitions(struct NFA& nfa) {
    LACE_ME;

    std::vector<struct Transition> transitions;

    uint8_t* path_in_mtbdd_to_leaf = (uint8_t*) malloc(sizeof(uint8_t) * nfa.var_count);
    assert(path_in_mtbdd_to_leaf != NULL);

    for (auto origin_state: nfa.states) {
        MTBDD state_transitions = nfa.transitions[origin_state];
        MTBDD leaf = sylvan::mtbdd_enum_first(state_transitions, nfa.vars, path_in_mtbdd_to_leaf, NULL);

        while (leaf != sylvan::mtbdd_false) {
            Transition_Destination_Set* tds = (Transition_Destination_Set*) sylvan::mtbdd_getvalue(leaf);
            for (auto dest_state: tds->destination_set) {
                unpack_dont_care_bits_in_mtbdd_path(path_in_mtbdd_to_leaf, nfa.var_count, transitions, 0, origin_state, dest_state);
            }

            leaf = sylvan::mtbdd_enum_next(state_transitions, nfa.vars, path_in_mtbdd_to_leaf, NULL);
        }
    }

    free(path_in_mtbdd_to_leaf);
    return transitions;
}

std::string transition_to_str(const struct Transition& transition) {
    std::stringstream str_stream;
    str_stream << "Transition{.origin = " << transition.from;
    str_stream << ", .symbols = (";
    if (!transition.symbol.empty()) {
        auto bit_iter = transition.symbol.begin();
        str_stream << (int) *bit_iter++;
        for (; bit_iter != transition.symbol.end(); bit_iter++) str_stream << ", " << (int) *bit_iter;
    }
    str_stream <<  "), .destination = " << transition.to << "}";
    return str_stream.str();
}

bool Transition::operator==(const Transition& other) const {
    return from == other.from && to == other.to && symbol == other.symbol;
}

/*
The MTBDD pad closure works in two steps:
1. Build a 'frontier' - an MTBDD mapping alphabet symbols to all states that can reach
   an accepting state via the corresponding symbol
2. Use the frontier to augment all transition MTBDDs in case that no final state
   can be reached directly, but it can be reached via a series of transitions along
   certain alhabet symbol (decided using the frontier)
 */
void NFA::project_variable_away(sylvan::BDDVAR var) {
    LACE_ME;
    using namespace sylvan; // mtbdd_abstract is a Lace task macro and cannot be namespace-qualified
    sylvan::BDDSET vars_to_project_away = sylvan::mtbdd_set_from_array(&var, 1);
    sylvan::mtbdd_ref(vars_to_project_away);

    for (auto& [state, transition_mtbdd] : transitions) {
        sylvan::MTBDD projected_mtbdd = mtbdd_abstract(transition_mtbdd, vars_to_project_away,
                                                       TASK(project_variable_away_abstract_op));
        sylvan::mtbdd_ref(projected_mtbdd);
        sylvan::mtbdd_deref(transition_mtbdd);
        transition_mtbdd = projected_mtbdd;
    }
    sylvan::mtbdd_deref(vars_to_project_away);

    if (sylvan::mtbdd_set_contains(vars, var)) {
        sylvan::BDDSET remaining_vars = sylvan::mtbdd_set_remove(vars, var);
        sylvan::mtbdd_ref(remaining_vars);
        sylvan::mtbdd_deref(vars);
        vars = remaining_vars;
        var_count -= 1;
    }
}

void NFA::perform_pad_closure() {
    if (states.empty()) return;

    Interrupt_Guard interrupt_guard;

    g_pad_closure_stats.calls += 1;
    g_pad_closure_stats.states_seen += states.size();
    auto pad_stats_frontier_start = std::chrono::steady_clock::now();

    LACE_ME;
    using namespace sylvan; // @Cleanup: Remove this once we migrate to the new Sylvan version

    Transition_Destination_Set frontier_init(std::vector<State>(this->final_states.begin(), this->final_states.end()));

    MTBDD frontier = sylvan::mtbdd_makeleaf(g_solver_context->leaf_id_store.transition_set,
                                            reinterpret_cast<u64>(&frontier_init));

    sylvan::mtbdd_ref(frontier);
    bool was_frontier_modified = true;

    while (was_frontier_modified) {
        AMAYA_CHECK_INTERRUPT();

        MTBDD this_iter_start_frontier = frontier;  // Frontier created at the end of this iteration
        MTBDD this_iter_end_frontier   = frontier;  // Frontier after we propagate everything in this iteration

        sylvan::mtbdd_ref(this_iter_start_frontier);
        sylvan::mtbdd_ref(this_iter_end_frontier);

        g_pad_closure_stats.frontier_passes += 1;

        for (auto& [origin, state_mtbdd]: transitions) {
            g_pad_closure_stats.frontier_applies += 1;
            MTBDD tmp_frontier = mtbdd_applyp(state_mtbdd, this_iter_end_frontier, origin, TASK(build_pad_closure_fronier_op), AMAYA_EXTEND_FRONTIER_OP_ID);

            sylvan::mtbdd_ref(tmp_frontier);
            sylvan::mtbdd_deref(this_iter_end_frontier);

            this_iter_end_frontier = tmp_frontier;
        }

        was_frontier_modified = (this_iter_end_frontier != this_iter_start_frontier);

        // frontier, start_frontier, end_frontier are all referenced
        sylvan::mtbdd_deref(frontier);
        frontier = this_iter_end_frontier;
        sylvan::mtbdd_deref(this_iter_start_frontier);
        // Only end_frontier is now referenced, and it is assigned above to fronier --->
        // only frontier is referenced
    }

    g_pad_closure_stats.frontier_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_frontier_start).count();
    auto pad_stats_augment_start = std::chrono::steady_clock::now();

    State new_final_state = *states.rbegin() + 1;

    Pad_Closure_Info2 pad_closure_info = {.new_final_state = new_final_state, .final_states = &final_states};
    g_pad_closure_info = &pad_closure_info;

    const u64 current_pad_closure_id = get_next_operation_id();

    bool was_any_transition_added = false;
    for (auto& state_transition_pair: transitions) {
        g_pad_closure_stats.augment_applies += 1;
        State origin_state = state_transition_pair.first;
        MTBDD old_mtbdd = state_transition_pair.second;
        state_transition_pair.second = mtbdd_applyp(state_transition_pair.second,
                                                    frontier,
                                                    static_cast<u64>(origin_state),
                                                    TASK(add_pad_transitions_op),
                                                    current_pad_closure_id);
        // Increase the ref counter regardless of whether the automaton has been modified
        // to maintain the invariant that any automaton resulting from an operation should
        // have all of its mtbdds referenced. Therefore, an input automaton from Python
        // will have all its MTBDDs ref'd, the output automaton will have its MTBDD's ref'd
        // separetely, and thus python GC will correctly decrement ref counts for both automatons.
        sylvan::mtbdd_ref(state_transition_pair.second);

        if (old_mtbdd != state_transition_pair.second) was_any_transition_added = true;
    }

    if (was_any_transition_added) {
        states.insert(new_final_state);
        final_states.insert(new_final_state);
        PRINT_DEBUG("Added a new final state " << new_final_state << " during pad closue.");
    }

    g_pad_closure_stats.augment_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pad_stats_augment_start).count();

    sylvan::mtbdd_deref(frontier); // -frontier
}

static void collect_reachable_states_from_mtbdd_leaves_rec(MTBDD root, std::set<State>& output, std::unordered_set<MTBDD>& visited) {
    if (root == sylvan::mtbdd_false) {
        return;
    }

    // Transition MTBDDs are DAGs with heavily shared subtrees (e.g. the one of an atom over many
    // variables), so walking them as trees costs time proportional to the number of paths, which is
    // exponential in the number of variables. Visit every node once.
    if (!visited.insert(root).second) {
        return;
    }

    if (sylvan::mtbdd_isleaf(root)) {
        auto raw_leaf_value = sylvan::mtbdd_getvalue(root);
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(raw_leaf_value);

        output.insert(leaf_contents->destination_set.begin(), leaf_contents->destination_set.end());
    } else {
        collect_reachable_states_from_mtbdd_leaves_rec(sylvan::mtbdd_getlow(root), output, visited);
        collect_reachable_states_from_mtbdd_leaves_rec(sylvan::mtbdd_gethigh(root), output, visited);
    }
}

void collect_reachable_states_from_mtbdd_leaves(MTBDD root, std::set<State>& output) {
    std::unordered_set<MTBDD> visited;
    collect_reachable_states_from_mtbdd_leaves_rec(root, output, visited);
}

// Helper for NFA::get_state_post_with_some_symbol.
// `visited` ensures every MTBDD node is processed once: all paths reaching a node lead to the same leaves,
// so the first path found is a valid witness. The traversal is therefore linear in the number of MTBDD nodes
// rather than in the number of paths, which can be exponential in the number of tracks.
static void collect_post_with_some_symbol_rec(MTBDD node, State origin, std::vector<u8>& path,
                                              const std::unordered_map<u32, u64>& var_to_track,
                                              std::unordered_set<MTBDD>& visited,
                                              std::set<State>& seen_destinations,
                                              std::vector<Transition>& output) {
    if (node == sylvan::mtbdd_false) return;
    if (!visited.insert(node).second) return;  // Any path to a node is as good as any other

    if (sylvan::mtbdd_isleaf(node)) {
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(node));
        for (State destination : leaf_contents->destination_set) {
            if (seen_destinations.insert(destination).second) {
                output.push_back({.from = origin, .to = destination, .symbol = path});
            }
        }
        return;
    }

    u64 track = var_to_track.at(sylvan::mtbdd_getvar(node));
    path[track] = 0;
    collect_post_with_some_symbol_rec(sylvan::mtbdd_getlow(node), origin, path, var_to_track, visited, seen_destinations, output);
    path[track] = 1;
    collect_post_with_some_symbol_rec(sylvan::mtbdd_gethigh(node), origin, path, var_to_track, visited, seen_destinations, output);
    path[track] = 0;  // Tracks the MTBDD does not test along a path are don't-care; report them as 0
}

static std::unordered_map<u32, u64> compute_bdd_var_to_track_map(sylvan::BDDSET vars, u64 var_count) {
    std::vector<u32> var_arr(var_count);
    sylvan::mtbdd_set_to_array(vars, var_arr.data());
    std::unordered_map<u32, u64> var_to_track;
    for (u64 track = 0; track < var_count; track++) var_to_track[var_arr[track]] = track;
    return var_to_track;
}

static std::vector<Transition> compute_state_post_with_some_symbol(const std::unordered_map<State, sylvan::MTBDD>& transitions, State state, u64 var_count,
                                                                   const std::unordered_map<u32, u64>& var_to_track) {
    auto state_mtbdd_it = transitions.find(state);
    if (state_mtbdd_it == transitions.end()) return {};

    std::vector<u8> path(var_count, 0);
    std::unordered_set<MTBDD> visited;
    std::set<State> seen_destinations;
    std::vector<Transition> output;
    collect_post_with_some_symbol_rec(state_mtbdd_it->second, state, path, var_to_track, visited, seen_destinations, output);
    return output;
}

std::vector<Transition> NFA::get_state_post_with_some_symbol(State state) const {
    auto var_to_track = compute_bdd_var_to_track_map(vars, var_count);
    return compute_state_post_with_some_symbol(transitions, state, var_count, var_to_track);
}

bool NFA::find_model(const std::vector<State>& initial_states_in_exploration_order, const std::unordered_set<State>& final_states_to_reach,
                     bool mark_states_reached_by_empty_word_as_visited, std::vector<std::vector<u8>>& model) const {
    Interrupt_Guard interrupt_guard;

    // The words of the explored states form a tree; a state on the stack refers to the node of its word.
    struct Word_Tree_Node {
        s64 parent_node_idx;
        std::vector<u8> last_symbol;
    };
    const s64 EMPTY_WORD_NODE_IDX = -1;

    auto var_to_track = compute_bdd_var_to_track_map(vars, var_count);

    std::vector<Word_Tree_Node> word_tree;
    std::vector<std::pair<State, s64>> states_with_word_to_explore;
    std::unordered_set<State> states_waiting_for_exploration;
    std::unordered_set<State> visited_states;

    for (State initial_state : initial_states_in_exploration_order) {
        states_with_word_to_explore.push_back({initial_state, EMPTY_WORD_NODE_IDX});
        states_waiting_for_exploration.insert(initial_state);
    }

    u64 explored_state_count = 0;
    while (!states_with_word_to_explore.empty()) {
        if ((++explored_state_count & 0x3FF) == 0) AMAYA_CHECK_INTERRUPT();

        auto [state, word_node_idx] = states_with_word_to_explore.back();
        states_with_word_to_explore.pop_back();

        states_waiting_for_exploration.erase(state);
        if (word_node_idx != EMPTY_WORD_NODE_IDX || mark_states_reached_by_empty_word_as_visited) {
            visited_states.insert(state);
        }

        auto post = compute_state_post_with_some_symbol(transitions, state, var_count, var_to_track);
        for (auto& transition : post) {
            State destination = transition.to;
            // A state waiting for exploration is not final, otherwise the search would have ended.
            if (visited_states.contains(destination) || states_waiting_for_exploration.contains(destination)) continue;

            word_tree.push_back(Word_Tree_Node{word_node_idx, std::move(transition.symbol)});
            s64 destination_word_node_idx = static_cast<s64>(word_tree.size()) - 1;

            if (final_states_to_reach.contains(destination)) {
                model.clear();
                for (s64 node_idx = destination_word_node_idx; node_idx != EMPTY_WORD_NODE_IDX; node_idx = word_tree[node_idx].parent_node_idx) {
                    model.push_back(word_tree[node_idx].last_symbol);
                }
                std::reverse(model.begin(), model.end());
                return true;
            }

            states_with_word_to_explore.push_back({destination, destination_word_node_idx});
            states_waiting_for_exploration.insert(destination);
        }
    }
    return false;
}

std::set<State> NFA::get_state_post(State state) {
    std::set<State> reachable_states;

#if 0
    MTBDD transition_mtbdd = transitions[state];

    BDDSET relevant_vars = this->vars;
    u8 symbol[this->var_count];

    MTBDD leaf = sylvan::mtbdd_enum_first(transition_mtbdd, relevant_vars, symbol, NULL);
    while (leaf != sylvan::mtbdd_false) {
        auto raw_leaf_value = sylvan::mtbdd_getvalue(leaf);
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(raw_leaf_value);

        reachable_states.insert(leaf_contents->destination_set.begin(), leaf_contents->destination_set.end());

        leaf = sylvan::mtbdd_enum_next(transition_mtbdd, relevant_vars, symbol, NULL);
    }
#else
    collect_reachable_states_from_mtbdd_leaves(transitions[state], reachable_states);
#endif

    return reachable_states;
}

void NFA::remove_states(std::set<State>& states_to_remove) {
    LACE_ME;
    // The operation cache is keyed by a fresh operation id: keyed by the address of `states_to_remove`, a
    // later call whose set lives at the same address would reuse the leaves computed for another set.
    const u64 operation_id = get_next_operation_id();
    // The parameter of remove_states2_op: a bit set over the states from the smallest to the largest removed one.
    const State smallest_removed_state = states_to_remove.empty() ? 0 : *states_to_remove.begin();
    const u64 removed_state_span = states_to_remove.empty() ? 0 : *states_to_remove.rbegin() - smallest_removed_state + 1;
    Bit_Set::Block_Arena_Allocator removed_states_allocator =
        Bit_Set::create_allocator_for_n_states(std::max<u64>(removed_state_span, 1), 1, smallest_removed_state);
    Bit_Set::Bit_Set* removed_states = removed_states_allocator.alloc();
    for (State state : states_to_remove) removed_states->add_state(state);
    for (auto transitions_it = transitions.begin(); transitions_it != transitions.end(); ) {
        auto [state, state_transitions] = *transitions_it;

        if (states_to_remove.contains(state)) {
            sylvan::mtbdd_deref(state_transitions);
            transitions_it = transitions.erase(transitions_it);
        } else {
            using namespace sylvan;
            MTBDD new_state_transitions = mtbdd_uapplyp(state_transitions, TASK(remove_states2_op), operation_id,
                                                        reinterpret_cast<u64>(removed_states));
            sylvan::mtbdd_deref(state_transitions);
            sylvan::mtbdd_ref(new_state_transitions);
            transitions[state] = new_state_transitions;
            ++transitions_it;
        }
    }

    in_place_set_difference(states, states_to_remove);
    in_place_set_difference(final_states, states_to_remove);
    in_place_set_difference(initial_states, states_to_remove);
}

void NFA::write_into_mata_format(std::ostream &output_stream) const {
    output_stream << "@NFA-explicit\n";

    output_stream << "%States-enum";
    for (State state : this->states) {
        output_stream << " q" << state;
    }

    output_stream << "%Alphabet-auto\n";

    output_stream << "%Initial";
    for (State state : this->initial_states) {
        output_stream << " q" << state;
    }
    output_stream << "\n";

    output_stream << "%Final";
    for (State state : this->final_states) {
        output_stream << " q" << state;
    }
    output_stream << "\n";

    std::vector<Transition> transitions = this->get_symbolic_transitions();
    for (auto& transition : transitions) {
        output_stream << "q" << transition.from
                      << " ";
        for (u8 bit : transition.symbol) {
            const char* bit_str;
            switch (bit) {
                case 0: bit_str = "0"; break;
                case 1: bit_str = "1"; break;
                default: bit_str = "2";
            }
            output_stream << bit_str;
        }
        output_stream << " q" << transition.to << "\n";
    }
}

MTBDD compute_states_reaching_set_by_repeated_symbol(NFA& nfa, std::set<State>& states_to_reach) {
    LACE_ME;

    Transition_Destination_Set frontier_init (std::vector<State>(states_to_reach.begin(), states_to_reach.end()));

    MTBDD frontier = sylvan::mtbdd_makeleaf(g_solver_context->leaf_id_store.transition_set,
                                            reinterpret_cast<u64>(&frontier_init));
    sylvan::mtbdd_refs_push(frontier);

    bool was_frontier_modified = true;
    while (was_frontier_modified) {
        AMAYA_CHECK_INTERRUPT();

        MTBDD new_frontier = frontier;
        sylvan::mtbdd_refs_push(new_frontier);

        for (auto& [origin, state_mtbdd]: nfa.transitions) {
            using namespace sylvan;
            new_frontier = mtbdd_applyp(state_mtbdd, new_frontier, origin, TASK(build_pad_closure_fronier_op), AMAYA_EXTEND_FRONTIER_OP_ID);
            sylvan::mtbdd_refs_pop(1);
            sylvan::mtbdd_refs_push(new_frontier);
        }

        was_frontier_modified = (new_frontier != frontier);

        frontier = new_frontier;
        sylvan::mtbdd_refs_pop(1);
        sylvan::mtbdd_refs_push(frontier);
    }

    return frontier;
}


static void collect_distinct_leaves_rec(MTBDD node, std::unordered_set<MTBDD>& visited, std::vector<MTBDD>& leaves) {
    if (node == sylvan::mtbdd_false || !visited.insert(node).second) return;
    if (sylvan::mtbdd_isleaf(node)) {
        leaves.push_back(node);
        return;
    }
    collect_distinct_leaves_rec(sylvan::mtbdd_getlow(node), visited, leaves);
    collect_distinct_leaves_rec(sylvan::mtbdd_gethigh(node), visited, leaves);
}

/*
Backward breadth-first search from `states_to_reach`. The predecessor relation is indexed by MTBDD leaf
(the origins whose transition MTBDD contains the leaf, and the leaves containing each destination), since
the transition MTBDDs of different states share leaves: the index has one entry per (origin, distinct leaf)
and per (distinct leaf, destination) instead of one per (origin, destination).
*/
std::set<State> compute_states_reaching_set(const NFA& nfa, const std::set<State>& states_to_reach) {
    std::unordered_map<MTBDD, std::vector<State>> origins_of_leaf;
    std::unordered_set<MTBDD> visited_nodes;
    std::vector<MTBDD> leaves_of_origin;
    for (auto& [origin, transitions_of_origin] : nfa.transitions) {
        AMAYA_CHECK_INTERRUPT();
        visited_nodes.clear();
        leaves_of_origin.clear();
        collect_distinct_leaves_rec(transitions_of_origin, visited_nodes, leaves_of_origin);
        for (MTBDD leaf : leaves_of_origin) origins_of_leaf[leaf].push_back(origin);
    }

    std::unordered_map<State, std::vector<MTBDD>> leaves_containing_state;
    leaves_containing_state.reserve(nfa.states.size());
    for (auto& [leaf, origins] : origins_of_leaf) {
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(leaf));
        for (State destination : leaf_contents->destination_set) leaves_containing_state[destination].push_back(leaf);
    }

    std::set<State> reaching_states(states_to_reach);
    std::unordered_set<MTBDD> expanded_leaves;
    std::vector<State> worklist(states_to_reach.begin(), states_to_reach.end());
    while (!worklist.empty()) {
        State state = worklist.back();
        worklist.pop_back();

        auto leaves_it = leaves_containing_state.find(state);
        if (leaves_it == leaves_containing_state.end()) continue;
        for (MTBDD leaf : leaves_it->second) {
            if (!expanded_leaves.insert(leaf).second) continue;
            for (State origin : origins_of_leaf[leaf]) {
                if (reaching_states.insert(origin).second) worklist.push_back(origin);
            }
        }
    }

    return reaching_states;
}


void remove_nonfinishing_states(NFA& nfa) {
    if (nfa.states.empty()) return;

    Interrupt_Guard interrupt_guard;

    auto states_reaching_final = compute_states_reaching_set(nfa, nfa.final_states);

    std::set<State> states_to_remove;
    std::set_difference(nfa.states.begin(), nfa.states.end(),
                        states_reaching_final.begin(), states_reaching_final.end(),
                        std::inserter(states_to_remove, states_to_remove.begin()));

    if (!states_to_remove.empty()) nfa.remove_states(states_to_remove);

    if (nfa.states.empty()) {
        nfa.states.insert(1);
        nfa.initial_states.insert(1);

        u8 symbol[nfa.var_count];
        for (u64 i = 0; i < nfa.var_count; i++) {
            symbol[i] = 2;
        }
        nfa.add_transition(1, 1, symbol);
    }
}


NFA rename_vars(NFA& nfa, const unordered_map<u32, u32>& renaming) {
    LACE_ME;
    Interrupt_Guard interrupt_guard;

    const u64 vars_cnt = sylvan::mtbdd_set_count(nfa.vars);
    std::vector<u32> old_vars(vars_cnt);
    sylvan::mtbdd_set_to_array(nfa.vars, old_vars.data());  // Sylvan hands these back in ascending order

    sylvan::BDDSET new_vars = sylvan::mtbdd_set_empty();
    sylvan::MTBDDMAP compose_map = sylvan::mtbdd_map_empty();

    s64 prev_new_var = -1;
    for (u32 old_var: old_vars) {
        auto renaming_it = renaming.find(old_var);
        u32 new_var = (renaming_it != renaming.end()) ? renaming_it->second : old_var;

        // A renaming that does not preserve the order of the vars it touches (including one that
        // maps two distinct old vars onto the same new one) would hand mtbdd_compose an out-of-order
        // substitution and corrupt the resulting MTBDD's canonical form - catch it here instead.
        if (static_cast<s64>(new_var) <= prev_new_var) {
            throw std::invalid_argument("rename_vars: renaming does not preserve the order of the automaton's vars");
        }
        prev_new_var = new_var;

        new_vars = sylvan::mtbdd_set_add(new_vars, new_var);
        if (new_var != old_var) {
            compose_map = sylvan::mtbdd_map_add(compose_map, old_var, sylvan::mtbdd_ithvar(new_var));
        }
    }

    sylvan::mtbdd_refs_push(compose_map);

    NFA result(new_vars, vars_cnt);
    result.states         = nfa.states;
    result.initial_states = nfa.initial_states;
    result.final_states   = nfa.final_states;
    result.flags          = nfa.flags;

    for (auto& [state, state_mtbdd]: nfa.transitions) {
        AMAYA_CHECK_INTERRUPT();

        using namespace sylvan;
        MTBDD renamed_mtbdd = mtbdd_compose(state_mtbdd, compose_map);
        sylvan::mtbdd_ref(renamed_mtbdd);
        result.transitions.emplace(state, renamed_mtbdd);
    }

    sylvan::mtbdd_refs_pop(1);

    return result;
}


void setup_intersection_info_for_postless_pruning(Intersection_Info2& info, NFA& left, NFA& right) {
#if INTERSECTION_DETECT_STATES_WITH_NO_POST
    for (auto& final_state: left.final_states) {
        if (left.transitions[final_state] == sylvan::mtbdd_false) {
            info.left_states_without_post.push_back(final_state);
        }
    }
    for (auto& final_state: right.final_states) {
        if (right.transitions[final_state] == sylvan::mtbdd_false) {
            info.right_states_without_post.push_back(final_state);
        }
    }

    info.left_final_states  = &left.final_states;
    info.right_final_states = &right.final_states;
#endif
}


NFA compute_nfa_intersection(NFA& left, NFA& right) {
    LACE_ME;
    Interrupt_Guard interrupt_guard;
    typedef std::pair<State, State> Product_State;

    std::vector<Intersection_Discovery> work_queue;
    Intersection_Info2 intersection_info = {.seen_products = {}, .work_queue = work_queue};

    setup_intersection_info_for_postless_pruning(intersection_info, left, right);

    sylvan::BDDSET intersection_vars = left.vars;

    const u64 right_vars_cnt = sylvan::mtbdd_set_count(right.vars);
    u32 right_vars[right_vars_cnt];
    sylvan::mtbdd_set_to_array(right.vars, right_vars);
    for (u64 i = 0; i < right_vars_cnt; i++) {
        intersection_vars = sylvan::mtbdd_set_add(intersection_vars, right_vars[i]);
    }

    NFA intersection_nfa(intersection_vars, sylvan::mtbdd_set_count(intersection_vars));

    work_queue.reserve(left.initial_states.size() * right.initial_states.size());

    for (auto& left_init_state: left.initial_states) {
        for (auto& right_init_state: right.initial_states) {
            auto product_state = std::make_pair(left_init_state, right_init_state);
            auto handle = static_cast<State>(intersection_info.seen_products.size());
            intersection_info.seen_products.emplace(product_state, handle);
            intersection_nfa.initial_states.emplace(handle);

            work_queue.push_back({.left = product_state.first, .right = product_state.second, .handle = handle});
        }
    }

    const u64 current_intersection_op_id = get_next_operation_id();

    while (!work_queue.empty()) {
        AMAYA_CHECK_INTERRUPT();

        auto explored_product = work_queue.back();
        work_queue.pop_back();

        intersection_nfa.states.insert(explored_product.handle);

        MTBDD left_mtbdd = left.transitions[explored_product.left];
        MTBDD right_mtbdd = right.transitions[explored_product.right];

        if (left.final_states.contains(explored_product.left) && right.final_states.contains(explored_product.right)) {
            intersection_nfa.final_states.insert(explored_product.handle);
        }

        using namespace sylvan;
        sylvan::MTBDD product_mtbdd = mtbdd_applyp(left_mtbdd, right_mtbdd, reinterpret_cast<u64>(&intersection_info),
                                                   TASK(transitions_intersection2_op), current_intersection_op_id);
        sylvan::mtbdd_ref(product_mtbdd);
        intersection_nfa.transitions[explored_product.handle] = product_mtbdd;
    }

#if INTERSECTION_REMOVE_NONFINISHING_STATES
    remove_nonfinishing_states(intersection_nfa);
#endif

    return intersection_nfa;
}

extern u64 union_applied_cnt;

NFA determinize_nfa(NFA& nfa) {
    LACE_ME;
    Interrupt_Guard interrupt_guard;
    NFA result(nfa.vars, nfa.var_count);

    std::vector<std::pair<const Macrostate, State>*> work_queue;
    Determinization_Context ctx = {.known_macrostates = {}, .work_queue = work_queue, .is_trapstate_needed=false};

    // Speculatively prepare trap state in case it is needed
    {
        Macrostate trap_macrostate{};
        State trapstate_handle = static_cast<State>(ctx.known_macrostates.size());
        auto emplace_status = ctx.known_macrostates.emplace(trap_macrostate, trapstate_handle);
        ctx.trapstate_handle = trapstate_handle;
    }

    // Prepare intitial state and populate work queue
    {
        Macrostate initial_state(nfa.initial_states.begin(), nfa.initial_states.end());
        State initial_handle = static_cast<State>(ctx.known_macrostates.size());
        auto emplace_status = ctx.known_macrostates.emplace(initial_state, initial_handle);
        result.initial_states.insert(initial_handle);
        work_queue.push_back(&(*emplace_status.first));
    }

    u8 path_in_transitions_mtbdd[nfa.var_count];

    const u64 current_determinization_op_id = get_next_operation_id();

    u64 total_state_size = 0;
    u64 processed_states = 0;
    union_applied_cnt = 0;
    std::vector<sylvan::MTBDD> level, next_level;

    while (!work_queue.empty()) {
        AMAYA_CHECK_INTERRUPT();

        auto current_macrostate_entry = work_queue.back();
        work_queue.pop_back();

        auto& macrostate = current_macrostate_entry->first;
        auto& handle = current_macrostate_entry->second;

        result.states.insert(handle);
        if (!is_set_intersection_empty(macrostate.begin(), macrostate.rbegin(), macrostate.end(),
                                       nfa.final_states.begin(), nfa.final_states.rbegin(), nfa.final_states.end())) {
            result.final_states.insert(handle);
        }

        // Union the members' MTBDDs pairwise (balanced reduction tree) instead of folding them into
        // one accumulator: every leaf created on level i is the union of 2^i member leaves, so the
        // intermediate set leaves on a path sum to O(k log k) states instead of O(k^2) for a
        // macrostate of k members. These intermediate leaves are heap-allocated and live until the
        // next sylvan GC, which only runs when the node table fills up.
        level.clear();
        for (auto& macrostate_member: macrostate) {
            auto it = nfa.transitions.find(macrostate_member);
            if (it != nfa.transitions.end() && it->second != sylvan::mtbdd_false) level.push_back(it->second);
        }
        u64 pushed_refs = 0;
        while (level.size() > 1) {
            next_level.clear();
            for (u64 i = 0; i + 1 < level.size(); i += 2) {
                using namespace sylvan;
                sylvan::MTBDD u = mtbdd_applyp(level[i], level[i+1], 0u, TASK(transitions_union_op), AMAYA_UNION_OP_ID);
                sylvan::mtbdd_refs_push(u);
                pushed_refs++;
                next_level.push_back(u);
            }
            if (level.size() % 2) next_level.push_back(level.back());
            level.swap(next_level);
        }
        sylvan::MTBDD macrostate_transitions = level.empty() ? sylvan::mtbdd_false : level[0];

        using namespace sylvan;
        MTBDD transition_mtbdd = mtbdd_uapplyp(macrostate_transitions,
                                               TASK(replace_macrostates_with_handles_op),
                                               current_determinization_op_id,
                                               reinterpret_cast<u64>(&(ctx)));

        sylvan::mtbdd_ref(transition_mtbdd);
        sylvan::mtbdd_refs_pop(pushed_refs);
        result.transitions.emplace(handle, transition_mtbdd);

        total_state_size += current_macrostate_entry->first.size();
        processed_states += 1;
    }

    // std::cout << "# Determinization stats: \n";
    // std::cout << "Union has been applied " << union_applied_cnt << " times.\n";
    // std::cout << "Total states processed: " << processed_states << ".\n";
    // std::cout << "Average macrostate size: " << total_state_size / static_cast<double>(processed_states) << ".\n";

    if (ctx.is_trapstate_needed) {
        result.states.insert(ctx.trapstate_handle);
        u64 all_bits_dont_care_mask = static_cast<u64>(-1);
        result.add_transition(ctx.trapstate_handle, ctx.trapstate_handle, 0, all_bits_dont_care_mask);
    }

    PRINT_DEBUG(" ------ <Determinization> ------ ");
    for (auto& [macrostate, handle]: ctx.known_macrostates) {
        PRINT_DEBUG(handle << " :: " << macrostate);
    }
    PRINT_DEBUG(" ------ </Determinization> ------ ");

    return result;
}

std::ostream& operator<<(std::ostream& output, const NFA& nfa) {
    output << "NFA{" << std::endl;
    output << "  states: "  << nfa.states << std::endl;
    output << "  final_states: "  << nfa.final_states << std::endl;
    output << "  initial_states: "  << nfa.initial_states << std::endl;
    output << "  var_count: "  << nfa.var_count << std::endl;
    output << "  vars: "  << nfa.vars << std::endl;
    output << "}";
    return output;
}

inline
sylvan::MTBDD traverse_mtbdd_along_variables(sylvan::MTBDD mtbdd, uint32_t* vars, uint64_t var_count, uint8_t* path) {
    // We have to do a more careful traversal, as we generate path in the overall MTBDD for the partition
    // (union of all MTBDDs for the states in the partition), therefore, the MTBDD `mtbdd` for state
    // or the overall MTBDD might have different variables as don't care.
    auto top_mtbdd_var = sylvan::mtbdd_getvar(mtbdd);
    uint64_t var_index = 0;
    while (var_index < var_count && !sylvan::mtbdd_isleaf(mtbdd)) {
        if (top_mtbdd_var == vars[var_index]) {
            switch (path[var_index]) {
                case 0:
                    mtbdd = sylvan::mtbdd_getlow(mtbdd);
                    break;
                case 1:
                    mtbdd = sylvan::mtbdd_gethigh(mtbdd);
                    break;
                default:
                    // Overall MTBDD is don't-care for this variable, but the state MTBDD cares. As the overall
                    // MTBDD is a union of all state MTBDDs, if it is a don't care for some variable, then it means
                    // that the same subtrees have been the result of the union operation. Therefore, does not matter
                    // which way we go in the state MTBDD, as long as we have a consistent decision strategy in all
                    // state MTBDDs. Using a consistent strategy means that in an individual state MTBDD we might reach
                    // a different leaf as when using some other strategy, however, as the subtrees in the overall MTBDD
                    // are the same, there must exist other state(s) from the partition, that will contribute with the missing
                    // destination states.
                    mtbdd = sylvan::mtbdd_getlow(mtbdd);
                    break;
            }
            top_mtbdd_var = sylvan::mtbdd_getvar(mtbdd);
        }
        var_index++;
    }

    assert(sylvan::mtbdd_isleaf(mtbdd));
    return mtbdd;
}

inline
bool should_explore_partition(std::vector<std::set<State>>& to_explore, std::set<std::set<State>>& known_partitions, std::set<State>& new_partition) {
    bool is_partition_in_to_explore = std::find(to_explore.begin(), to_explore.end(), new_partition) != to_explore.end();
    // bool is_partition_known = known_partitions.find(new_partition) != known_partitions.end();
    return !is_partition_in_to_explore; // !is_partition_known;
}


std::pair<std::set<State>, std::set<State>> fragment_partition_using_dest(const std::set<State>& partition, const std::set<State>& dest_states) {
    std::set<State> intersection, difference;

    std::set_intersection(partition.begin(), partition.end(),
                          dest_states.begin(), dest_states.end(),
                          std::inserter(intersection, intersection.begin()));

    // @Optimize: Do not compute the difference if we know that intersection is the same as dest_states
    std::set_difference(partition.begin(), partition.end(),
                        intersection.begin(), intersection.end(),
                        std::inserter(difference, difference.begin()));

    return {intersection, difference};
}


struct Partition_Refinement {
    MTBDD eq_class_mtbdd;
    State previous_eq_class_id;

    bool operator==(const Partition_Refinement& other) const {
        return (eq_class_mtbdd == other.eq_class_mtbdd) && (previous_eq_class_id == other.previous_eq_class_id);
    }
};

template <>
struct std::hash<Partition_Refinement> {
    std::size_t operator() (const Partition_Refinement& part_refinement) const {
        std::size_t mtbdd_hash = std::hash<u64>{}(part_refinement.eq_class_mtbdd);
        std::size_t class_hash = std::hash<State>{}(part_refinement.previous_eq_class_id);
        std::size_t hash = class_hash + 0x9e3779b9 + (mtbdd_hash << 6) + (mtbdd_hash >> 2);
        return hash;
    }
};


// Drops the states of `nfa` that are not reachable from its initial states.
//
// Partition refinement runs over every state of the input DFA regardless of reachability, so an
// unreachable input state still gets its own equivalence class(es) - unlike the plain NFA backend's
// minimize_hopcroft, which only ever explores partitions reachable from the initial one. Removing
// them makes the two backends agree on what "minimal" means.
static void remove_states_unreachable_from_initial_states(NFA& nfa) {
    std::set<State> reachable_states = nfa.initial_states;
    std::vector<State> frontier(reachable_states.begin(), reachable_states.end());
    while (!frontier.empty()) {
        State state = frontier.back();
        frontier.pop_back();
        for (State successor : nfa.get_state_post(state)) {
            if (reachable_states.insert(successor).second) {
                frontier.push_back(successor);
            }
        }
    }

    std::set<State> unreachable_states;
    std::set_difference(nfa.states.begin(), nfa.states.end(),
                        reachable_states.begin(), reachable_states.end(),
                        std::inserter(unreachable_states, unreachable_states.begin()));

    if (!unreachable_states.empty()) {
        nfa.remove_states(unreachable_states);
    }
}

// Moore partition refinement with stable equivalence class ids.
//
// The signature of a state is its transition MTBDD with every destination replaced by the id of its
// equivalence class. When a class splits, one of its resulting groups keeps the class id and the other
// groups get fresh ids, so a signature changes only when a successor of the state moves to a fresh class.
// After the first round only the predecessors of the states that moved are re-signed (one mtbdd_uapplyp
// each), instead of every state in every round. The group that keeps the class id is the group whose states
// have the most predecessors in total (the first such group on a tie): the predecessors of the states that
// get a fresh id are the states re-signed in the next round.
//
// Requires: `dfa` has both final and nonfinal states, and `dfa.transitions` has an entry for every state
// of `dfa.states` and no other entries.
static NFA minimize_by_incremental_moore_refinement(NFA& dfa) {
    LACE_ME;

    const u64 state_count = dfa.states.size();
    std::vector<State> state_of_index(dfa.states.begin(), dfa.states.end());
    std::unordered_map<State, u64> index_of_state;
    index_of_state.reserve(state_count);
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        index_of_state[state_of_index[state_index]] = state_index;
    }

    // Initial partition: final states (class 0) and nonfinal states (class 1).
    std::vector<State> eq_class_id_of_index(state_count);
    Replace_States_With_Partition_Info replace_states_with_partition_info;
    g_replace_states_with_partition_info = &replace_states_with_partition_info;
    replace_states_with_partition_info.state_to_eq_class_id.reserve(state_count);
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        State state = state_of_index[state_index];
        eq_class_id_of_index[state_index] = dfa.final_states.contains(state) ? 0 : 1;
        replace_states_with_partition_info.state_to_eq_class_id[state] = eq_class_id_of_index[state_index];
    }
    State next_fresh_eq_class_id = 2;
    u64 eq_class_count = 2;

    std::vector<std::vector<u64>> predecessor_indices_of_index(state_count);
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        for (State successor: dfa.get_state_post(state_of_index[state_index])) {
            auto successor_index_it = index_of_state.find(successor);
            if (successor_index_it != index_of_state.end()) {
                predecessor_indices_of_index[successor_index_it->second].push_back(state_index);
            }
        }
    }

    std::vector<sylvan::MTBDD> signature_of_index(state_count, sylvan::mtbdd_invalid);
    std::vector<u64> indices_to_resign(state_count);
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        indices_to_resign[state_index] = state_index;
    }
    std::vector<bool> is_index_scheduled_for_resigning(state_count, false);

    const u64 operation_id = get_next_operation_id();
    u64 iteration_num = 0;

    std::unordered_map<Partition_Refinement, u64> group_index_of_refinement;
    std::vector<u64> group_index_of_state_index(state_count);
    std::vector<State> previous_eq_class_id_of_group;
    std::vector<State> new_eq_class_id_of_group;
    std::vector<u64> predecessor_count_of_group;
    // Class ids are below the number of states, so the group keeping a class id can be indexed by the class id.
    const u64 no_group = std::numeric_limits<u64>::max();
    std::vector<u64> group_keeping_eq_class_id(state_count, no_group);

    while (true) {
        AMAYA_CHECK_INTERRUPT();

        for (u64 state_index: indices_to_resign) {
            using namespace sylvan;
            sylvan::MTBDD new_signature = mtbdd_uapplyp(dfa.transitions[state_of_index[state_index]],
                                                        TASK(replace_states_with_partition_ids_op),
                                                        operation_id, iteration_num);
            sylvan::mtbdd_ref(new_signature);
            if (signature_of_index[state_index] != sylvan::mtbdd_invalid) {
                sylvan::mtbdd_deref(signature_of_index[state_index]);
            }
            signature_of_index[state_index] = new_signature;
        }

        // Group states by (signature, current class); every group is a class of the refined partition.
        group_index_of_refinement.clear();
        previous_eq_class_id_of_group.clear();
        for (u64 state_index = 0; state_index < state_count; state_index++) {
            Partition_Refinement refinement = {.eq_class_mtbdd = signature_of_index[state_index],
                                               .previous_eq_class_id = eq_class_id_of_index[state_index]};
            auto [group_it, is_new_group] = group_index_of_refinement.emplace(refinement, previous_eq_class_id_of_group.size());
            if (is_new_group) {
                previous_eq_class_id_of_group.push_back(eq_class_id_of_index[state_index]);
            }
            group_index_of_state_index[state_index] = group_it->second;
        }
        iteration_num++;

        if (previous_eq_class_id_of_group.size() == eq_class_count) break;  // No class was split - fixpoint

        // The group of every previous class whose states have the most predecessors keeps the class id, the
        // other groups get fresh ids.
        predecessor_count_of_group.assign(previous_eq_class_id_of_group.size(), 0);
        for (u64 state_index = 0; state_index < state_count; state_index++) {
            u64 group_index = group_index_of_state_index[state_index];
            predecessor_count_of_group[group_index] += predecessor_indices_of_index[state_index].size();
        }
        for (u64 group_index = 0; group_index < previous_eq_class_id_of_group.size(); group_index++) {
            State previous_eq_class_id = previous_eq_class_id_of_group[group_index];
            u64& group_keeping_class_id = group_keeping_eq_class_id[previous_eq_class_id];

            bool is_class_id_unassigned = (group_keeping_class_id == no_group);
            if (is_class_id_unassigned) {
                group_keeping_class_id = group_index;
                continue;
            }

            u64 predecessor_count_of_kept_group = predecessor_count_of_group[group_keeping_class_id];
            bool has_group_more_predecessors = (predecessor_count_of_group[group_index] > predecessor_count_of_kept_group);
            if (has_group_more_predecessors) {
                group_keeping_class_id = group_index;
            }
        }
        new_eq_class_id_of_group.assign(previous_eq_class_id_of_group.size(), 0);
        for (u64 group_index = 0; group_index < previous_eq_class_id_of_group.size(); group_index++) {
            State previous_eq_class_id = previous_eq_class_id_of_group[group_index];
            bool does_group_keep_class_id = group_keeping_eq_class_id[previous_eq_class_id] == group_index;
            new_eq_class_id_of_group[group_index] = does_group_keep_class_id ? previous_eq_class_id : next_fresh_eq_class_id++;
        }
        for (State previous_eq_class_id: previous_eq_class_id_of_group) {
            group_keeping_eq_class_id[previous_eq_class_id] = no_group;
        }
        eq_class_count = previous_eq_class_id_of_group.size();

        indices_to_resign.clear();
        for (u64 state_index = 0; state_index < state_count; state_index++) {
            State new_eq_class_id = new_eq_class_id_of_group[group_index_of_state_index[state_index]];
            if (new_eq_class_id == eq_class_id_of_index[state_index]) continue;

            eq_class_id_of_index[state_index] = new_eq_class_id;
            replace_states_with_partition_info.state_to_eq_class_id[state_of_index[state_index]] = new_eq_class_id;
            for (u64 predecessor_index: predecessor_indices_of_index[state_index]) {
                if (!is_index_scheduled_for_resigning[predecessor_index]) {
                    is_index_scheduled_for_resigning[predecessor_index] = true;
                    indices_to_resign.push_back(predecessor_index);
                }
            }
        }
        for (u64 predecessor_index: indices_to_resign) {
            is_index_scheduled_for_resigning[predecessor_index] = false;
        }
    }

    g_replace_states_with_partition_info = nullptr;

    // At the fixpoint, the signature of every state is the transition MTBDD of its class.
    NFA result_nfa(dfa.vars, dfa.var_count);
    State initial_state = *dfa.initial_states.begin();  // It is a DFA, therefore there is only one initial state
    result_nfa.initial_states.insert(eq_class_id_of_index[index_of_state[initial_state]]);
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        State eq_class_id = eq_class_id_of_index[state_index];
        if (!result_nfa.states.insert(eq_class_id).second) continue;

        result_nfa.transitions[eq_class_id] = signature_of_index[state_index];
        sylvan::mtbdd_ref(signature_of_index[state_index]);
        if (dfa.final_states.contains(state_of_index[state_index])) {
            result_nfa.final_states.insert(eq_class_id);
        }
    }
    for (u64 state_index = 0; state_index < state_count; state_index++) {
        sylvan::mtbdd_deref(signature_of_index[state_index]);
    }

    remove_states_unreachable_from_initial_states(result_nfa);
    return result_nfa;
}

NFA minimize_hopcroft(NFA& nfa) {
    LACE_ME;
    Interrupt_Guard interrupt_guard;

    if (nfa.final_states.empty()) {
        // The empty-language automaton still needs a state to be well-formed (an initial, non-final
        // state with a universal self-loop) - unlike the accept-all case just below, this used to
        // default-construct `result` with no states/initial_states at all, silently returning a
        // 0-state NFA that every caller downstream (complement, intersection, satisfiability checks)
        // assumes cannot happen.
        NFA result(nfa.vars, nfa.var_count, {0}, {}, {0});
        result.add_universal_transition(0, 0);
        return result;
    }

    if (nfa.final_states.size() == nfa.states.size()) {

        NFA result(nfa.vars, nfa.var_count, {0, 1}, {1}, {0});

        result.add_universal_transition(0, 1);
        result.add_universal_transition(1, 1);
        return result;
    }

    bool every_state_has_transitions_entry = nfa.transitions.size() == nfa.states.size();
    for (State state: nfa.states) {
        if (!every_state_has_transitions_entry) break;
        every_state_has_transitions_entry = nfa.transitions.contains(state);
    }
    if (every_state_has_transitions_entry) {
        return minimize_by_incremental_moore_refinement(nfa);
    }

    // Fallback for DFAs whose transitions do not have exactly one entry per state: every round re-signs all
    // states. Create initial partitions
    std::set<State> nonfinal_states_ordered;
    std::set_difference(nfa.states.begin(), nfa.states.end(),
                        nfa.final_states.begin(), nfa.final_states.end(),
                        std::inserter(nonfinal_states_ordered, nonfinal_states_ordered.begin()));

    PRINT_DEBUG("Minimizing automaton " << nfa);

    typedef std::set<State> EqClass;
    std::map<EqClass, State> partition = {
        {nfa.final_states, 0},
        {nonfinal_states_ordered, 1},
    };


    Replace_States_With_Partition_Info replace_states_with_partition_info;
    g_replace_states_with_partition_info = &replace_states_with_partition_info;

    // Refine partitions untill fixpoint
    u64 iteration_num = 0;
    u64 operation_id = get_next_operation_id();

    bool was_partition_refined = false;
    std::unordered_map<Partition_Refinement, EqClass> mtbdd_to_eq_class;

    do {
        AMAYA_CHECK_INTERRUPT();

        sylvan::mtbdd_refs_pop(mtbdd_to_eq_class.size());
        mtbdd_to_eq_class.clear();

        // Create mapping to map states to their equivalence class
        for (auto& [eq_class, eq_class_id]: partition) {
            for (auto& state: eq_class) {
                replace_states_with_partition_info.state_to_eq_class_id[state] = eq_class_id;
            }
        }

        // Apply uapply on every state MTBDD that converts the leaf contents {<some_state>} into {[<some_state>]_current_partition}
        for (auto [state, state_mtbdd]: nfa.transitions) {
            using namespace sylvan;
            sylvan::MTBDD state_eq_mtbdd = mtbdd_uapplyp(state_mtbdd,
                                                         TASK(replace_states_with_partition_ids_op),
                                                         operation_id,
                                                         iteration_num);

            State previous_eq_class_id = replace_states_with_partition_info.state_to_eq_class_id[state];
            Partition_Refinement refinement = {.eq_class_mtbdd = state_eq_mtbdd, .previous_eq_class_id = previous_eq_class_id};

            auto [container_pos, was_inserted] = mtbdd_to_eq_class.emplace(refinement, (std::set<State>){state});
            if (was_inserted) {
                sylvan::mtbdd_refs_push(state_eq_mtbdd);
            } else {
                container_pos->second.insert(state);
            }
        }

#if DEBUG
        std::cout << "Refined this:\n";
        for (auto [eq_class, eq_class_idx]: partition) {
            std::cout << eq_class_idx << " - " << eq_class << "\n";
        }
        std::cout << "into:\n";
        for (auto [mtbdd, eq_class]: mtbdd_to_eq_class) {
            std::cout << " - " << eq_class << "\n";
        }
#endif

        std::map<EqClass, State> new_partition;
        for (auto [eq_class_mtbdd, eq_class]: mtbdd_to_eq_class) {
            new_partition.emplace(eq_class, new_partition.size());
        }
        if (mtbdd_to_eq_class.size() != partition.size()) {
            partition.swap(new_partition);
            was_partition_refined = true;
        } else {
            was_partition_refined = false;
        }

        iteration_num++;
    } while (was_partition_refined);

    g_replace_states_with_partition_info = nullptr;

#if DEBUG
    std::cout << "Fixpoint found. Partitions:" << std::endl;
    for (auto [eq_class, eq_class_id]: partition) {
        std::cout << " - " << eq_class << std::endl;
    }
#endif

    // Construct the NFA with states resulting from condensation according to computed eq. partitions
    NFA result_nfa(nfa.vars, nfa.var_count);

    // Setup result's initial state
    {
        State initial_state = *nfa.initial_states.begin();  // It is an DFA, therefore there is only one final state
        auto initial_eq_class_id = replace_states_with_partition_info.state_to_eq_class_id[initial_state];
        result_nfa.initial_states.insert(initial_eq_class_id);
    }

    // Use the computed MTBDDs from partition refining as they are already correct to setup result's transition
    {
        for (auto& [class_refinement, eq_class]: mtbdd_to_eq_class) {
            assert(!eq_class.empty());
            State class_state = *eq_class.begin();
            State class_id = replace_states_with_partition_info.state_to_eq_class_id[class_state];
            result_nfa.transitions[class_id] = class_refinement.eq_class_mtbdd;

            sylvan::mtbdd_ref(class_refinement.eq_class_mtbdd);

            result_nfa.states.insert(class_id);
            if (nfa.final_states.contains(class_state)) {
                result_nfa.final_states.insert(class_id);
            }
        }
    }

    sylvan::mtbdd_refs_pop(mtbdd_to_eq_class.size());

    remove_states_unreachable_from_initial_states(result_nfa);

    PRINT_DEBUG("Result has #states=" << result_nfa.states.size());

    return result_nfa;
}

NFA perform_pad_closure(NFA& nfa) {
    // We have to do a copy first becasu
    NFA nfa_copy = NFA(nfa);
    nfa_copy.perform_pad_closure();
    return nfa_copy;
}


std::ostream& operator<<(std::ostream& output, const Transition& transition) {
    output << "( " << transition.from << " --(";
    for (u8 symbol: transition.symbol) output << (char) ('0' + symbol) << ",";
    output << ")--> " << transition.to << ")";
    return output;
}

const char* bool_into_yes_no(bool it) {
   return (it ? "Yes" : "No");
}
