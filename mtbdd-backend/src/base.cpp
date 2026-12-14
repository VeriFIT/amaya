#include "../include/base.hpp"
#include "../include/custom_leaf.hpp"
#include "../include/operations.hpp"
#include "../include/sylvan-extra.h"

#include <lace.h>
#include <sylvan.h>

#include <algorithm>
#include <functional>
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
    // Iterates the transition map rather than 0, ..., state_count - 1: an NFA used as a transition container
    // by the Python side has arbitrary integers as states.
    std::vector<State> origins;
    origins.reserve(this->transitions.size());
    for (auto& [origin, origin_transitions] : this->transitions) origins.push_back(origin);
    std::sort(origins.begin(), origins.end());

    std::vector<Transition> transitions;
    for (auto state: origins) {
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

    for (State origin_state = 0; origin_state < static_cast<State>(nfa.state_count); origin_state++) {
        auto state_transitions_it = nfa.transitions.find(origin_state);
        if (state_transitions_it == nfa.transitions.end()) continue;
        MTBDD state_transitions = state_transitions_it->second;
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
    if (state_count == 0) return;

    Interrupt_Guard interrupt_guard;

    g_pad_closure_stats.calls += 1;
    g_pad_closure_stats.states_seen += state_count;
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

    State new_final_state = static_cast<State>(state_count);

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
        add_state();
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
    std::vector<bool> is_state_waiting_for_exploration(state_count, false);
    std::vector<bool> is_state_visited(state_count, false);

    for (State initial_state : initial_states_in_exploration_order) {
        states_with_word_to_explore.push_back({initial_state, EMPTY_WORD_NODE_IDX});
        is_state_waiting_for_exploration[initial_state] = true;
    }

    u64 explored_state_count = 0;
    while (!states_with_word_to_explore.empty()) {
        if ((++explored_state_count & 0x3FF) == 0) AMAYA_CHECK_INTERRUPT();

        auto [state, word_node_idx] = states_with_word_to_explore.back();
        states_with_word_to_explore.pop_back();

        is_state_waiting_for_exploration[state] = false;
        if (word_node_idx != EMPTY_WORD_NODE_IDX || mark_states_reached_by_empty_word_as_visited) {
            is_state_visited[state] = true;
        }

        auto post = compute_state_post_with_some_symbol(transitions, state, var_count, var_to_track);
        for (auto& transition : post) {
            State destination = transition.to;
            // A state waiting for exploration is not final, otherwise the search would have ended.
            if (is_state_visited[destination] || is_state_waiting_for_exploration[destination]) continue;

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
            is_state_waiting_for_exploration[destination] = true;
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

std::vector<State> NFA::remove_states(const std::set<State>& states_to_remove) {
    std::vector<State> new_state_of_old_state(state_count);
    u64 new_state_count = 0;
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        new_state_of_old_state[state] = states_to_remove.contains(state) ? REMOVED_STATE : static_cast<State>(new_state_count++);
    }
    renumber_states(new_state_of_old_state, new_state_count);
    return new_state_of_old_state;
}

static void apply_state_renumbering(NFA& nfa, const State_Renumbering& renumbering, u64 new_state_count,
                                    const std::function<State(State)>& new_state_of) {
    LACE_ME;
    // The operation cache is keyed by a fresh operation id: the leaves computed for one renumbering must not
    // be reused by another one whose parameter lives at the same address.
    const u64 operation_id = get_next_operation_id();

    std::unordered_map<State, sylvan::MTBDD> new_transitions;
    new_transitions.reserve(nfa.transitions.size());
    for (auto& [state, state_transitions] : nfa.transitions) {
        State new_state = new_state_of(state);
        if (new_state != REMOVED_STATE) {
            using namespace sylvan;
            MTBDD new_state_transitions = mtbdd_uapplyp(state_transitions, TASK(renumber_states_op), operation_id,
                                                        reinterpret_cast<u64>(&renumbering));
            sylvan::mtbdd_ref(new_state_transitions);
            new_transitions.emplace(new_state, new_state_transitions);
        }
        sylvan::mtbdd_deref(state_transitions);
    }
    nfa.transitions = std::move(new_transitions);

    std::set<State> new_initial_states, new_final_states;
    for (State state : nfa.initial_states) {
        State new_state = new_state_of(state);
        if (new_state != REMOVED_STATE) new_initial_states.insert(new_state);
    }
    for (State state : nfa.final_states) {
        State new_state = new_state_of(state);
        if (new_state != REMOVED_STATE) new_final_states.insert(new_state);
    }
    nfa.initial_states = std::move(new_initial_states);
    nfa.final_states   = std::move(new_final_states);
    nfa.state_count    = new_state_count;
}

void NFA::renumber_states(const std::vector<State>& new_state_of_old_state, u64 new_state_count) {
    State_Renumbering renumbering = {.new_state_of_old_state = &new_state_of_old_state, .new_state_of_old_state_map = nullptr};
    apply_state_renumbering(*this, renumbering, new_state_count,
                            [&](State state) { return new_state_of_old_state[state]; });
}

void NFA::rename_states(const std::unordered_map<State, State>& new_state_of_old_state, u64 new_state_count) {
    State_Renumbering renumbering = {.new_state_of_old_state = nullptr, .new_state_of_old_state_map = &new_state_of_old_state};
    apply_state_renumbering(*this, renumbering, new_state_count,
                            [&](State state) { return new_state_of_old_state.at(state); });
}

void NFA::write_into_mata_format(std::ostream &output_stream) const {
    output_stream << "@NFA-explicit\n";

    output_stream << "%States-enum";
    for (State state = 0; state < static_cast<State>(this->state_count); state++) {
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
std::vector<bool> compute_states_reaching_set(const NFA& nfa, const std::set<State>& states_to_reach) {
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

    std::vector<std::vector<MTBDD>> leaves_containing_state(nfa.state_count);
    for (auto& [leaf, origins] : origins_of_leaf) {
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(leaf));
        for (State destination : leaf_contents->destination_set) leaves_containing_state[destination].push_back(leaf);
    }

    std::vector<bool> is_reaching(nfa.state_count, false);
    for (State state : states_to_reach) is_reaching[state] = true;
    std::unordered_set<MTBDD> expanded_leaves;
    std::vector<State> worklist(states_to_reach.begin(), states_to_reach.end());
    while (!worklist.empty()) {
        State state = worklist.back();
        worklist.pop_back();

        for (MTBDD leaf : leaves_containing_state[state]) {
            if (!expanded_leaves.insert(leaf).second) continue;
            for (State origin : origins_of_leaf[leaf]) {
                if (!is_reaching[origin]) {
                    is_reaching[origin] = true;
                    worklist.push_back(origin);
                }
            }
        }
    }

    return is_reaching;
}


void remove_nonfinishing_states(NFA& nfa) {
    if (nfa.state_count == 0) return;

    Interrupt_Guard interrupt_guard;

    auto is_reaching_final_state = compute_states_reaching_set(nfa, nfa.final_states);

    std::set<State> states_to_remove;
    for (State state = 0; state < static_cast<State>(nfa.state_count); state++) {
        if (!is_reaching_final_state[state]) states_to_remove.insert(state);
    }

    if (!states_to_remove.empty()) nfa.remove_states(states_to_remove);

    if (nfa.state_count == 0) {
        State rejecting_state = nfa.add_state();
        nfa.initial_states.insert(rejecting_state);
        nfa.add_universal_transition(rejecting_state, rejecting_state);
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
    result.state_count    = nfa.state_count;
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
    // Every product state is numbered when discovered and explored afterwards.
    intersection_nfa.state_count = intersection_info.seen_products.size();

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

    // The trap state is numbered when first needed (replace_macrostates_with_handles_op).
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

    // Every known macrostate (including the trap state, if needed) has been numbered.
    result.state_count = ctx.known_macrostates.size();
    if (ctx.is_trapstate_needed) {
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
    output << "  state_count: "  << nfa.state_count << std::endl;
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


// Removes the states of `nfa` that are not reachable from its initial states and renumbers the others.
//
// Partition refinement runs over every state of the input DFA regardless of reachability, so an
// unreachable input state still gets its own equivalence class(es) - unlike the plain NFA backend's
// minimize_hopcroft, which only ever explores partitions reachable from the initial one. Removing
// them makes the two backends agree on what "minimal" means.
static void remove_states_unreachable_from_initial_states(NFA& nfa) {
    std::vector<bool> is_state_reachable(nfa.state_count, false);
    std::vector<State> frontier(nfa.initial_states.begin(), nfa.initial_states.end());
    for (State initial_state : frontier) is_state_reachable[initial_state] = true;
    while (!frontier.empty()) {
        State state = frontier.back();
        frontier.pop_back();
        for (State successor : nfa.get_state_post(state)) {
            if (!is_state_reachable[successor]) {
                is_state_reachable[successor] = true;
                frontier.push_back(successor);
            }
        }
    }

    std::set<State> unreachable_states;
    for (State state = 0; state < static_cast<State>(nfa.state_count); state++) {
        if (!is_state_reachable[state]) unreachable_states.insert(state);
    }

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
// get a fresh id are the states re-signed in the next round. A state without an entry in `dfa.transitions`
// has the empty signature (mtbdd_false).
//
// Requires: `dfa` has both final and nonfinal states.
static NFA minimize_by_incremental_moore_refinement(NFA& dfa) {
    LACE_ME;

    const u64 state_count = dfa.state_count;
    std::vector<sylvan::MTBDD> transitions_of_state(state_count, sylvan::mtbdd_false);
    for (auto& [state, state_transitions] : dfa.transitions) transitions_of_state[state] = state_transitions;

    // Initial partition: final states (class 0) and nonfinal states (class 1).
    Replace_States_With_Partition_Info replace_states_with_partition_info;
    std::vector<State>& eq_class_id_of_state = replace_states_with_partition_info.eq_class_id_of_state;
    eq_class_id_of_state.assign(state_count, 1);
    for (State final_state : dfa.final_states) eq_class_id_of_state[final_state] = 0;
    g_replace_states_with_partition_info = &replace_states_with_partition_info;
    State next_fresh_eq_class_id = 2;
    u64 eq_class_count = 2;

    std::vector<std::vector<State>> predecessors_of_state(state_count);
    std::set<State> successors;
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        successors.clear();
        collect_reachable_states_from_mtbdd_leaves(transitions_of_state[state], successors);
        for (State successor : successors) predecessors_of_state[successor].push_back(state);
    }

    std::vector<sylvan::MTBDD> signature_of_state(state_count, sylvan::mtbdd_invalid);
    std::vector<State> states_to_resign(state_count);
    for (State state = 0; state < static_cast<State>(state_count); state++) states_to_resign[state] = state;
    std::vector<bool> is_state_scheduled_for_resigning(state_count, false);

    const u64 operation_id = get_next_operation_id();
    u64 iteration_num = 0;

    std::unordered_map<Partition_Refinement, u64> group_index_of_refinement;
    std::vector<u64> group_index_of_state(state_count);
    std::vector<State> previous_eq_class_id_of_group;
    std::vector<State> new_eq_class_id_of_group;
    std::vector<u64> predecessor_count_of_group;
    // Class ids are below the number of states, so the group keeping a class id can be indexed by the class id.
    const u64 no_group = std::numeric_limits<u64>::max();
    std::vector<u64> group_keeping_eq_class_id(state_count, no_group);

    while (true) {
        AMAYA_CHECK_INTERRUPT();

        for (State state : states_to_resign) {
            using namespace sylvan;
            sylvan::MTBDD new_signature = mtbdd_uapplyp(transitions_of_state[state],
                                                        TASK(replace_states_with_partition_ids_op),
                                                        operation_id, iteration_num);
            sylvan::mtbdd_ref(new_signature);
            if (signature_of_state[state] != sylvan::mtbdd_invalid) {
                sylvan::mtbdd_deref(signature_of_state[state]);
            }
            signature_of_state[state] = new_signature;
        }

        // Group states by (signature, current class); every group is a class of the refined partition.
        group_index_of_refinement.clear();
        previous_eq_class_id_of_group.clear();
        for (State state = 0; state < static_cast<State>(state_count); state++) {
            Partition_Refinement refinement = {.eq_class_mtbdd = signature_of_state[state],
                                               .previous_eq_class_id = eq_class_id_of_state[state]};
            auto [group_it, is_new_group] = group_index_of_refinement.emplace(refinement, previous_eq_class_id_of_group.size());
            if (is_new_group) {
                previous_eq_class_id_of_group.push_back(eq_class_id_of_state[state]);
            }
            group_index_of_state[state] = group_it->second;
        }
        iteration_num++;

        if (previous_eq_class_id_of_group.size() == eq_class_count) break;  // No class was split - fixpoint

        // The group of every previous class whose states have the most predecessors keeps the class id, the
        // other groups get fresh ids.
        predecessor_count_of_group.assign(previous_eq_class_id_of_group.size(), 0);
        for (State state = 0; state < static_cast<State>(state_count); state++) {
            u64 group_index = group_index_of_state[state];
            predecessor_count_of_group[group_index] += predecessors_of_state[state].size();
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

        states_to_resign.clear();
        for (State state = 0; state < static_cast<State>(state_count); state++) {
            State new_eq_class_id = new_eq_class_id_of_group[group_index_of_state[state]];
            if (new_eq_class_id == eq_class_id_of_state[state]) continue;

            eq_class_id_of_state[state] = new_eq_class_id;
            for (State predecessor : predecessors_of_state[state]) {
                if (!is_state_scheduled_for_resigning[predecessor]) {
                    is_state_scheduled_for_resigning[predecessor] = true;
                    states_to_resign.push_back(predecessor);
                }
            }
        }
        for (State predecessor : states_to_resign) {
            is_state_scheduled_for_resigning[predecessor] = false;
        }
    }

    g_replace_states_with_partition_info = nullptr;

    // Every class id 0, ..., eq_class_count - 1 is in use (a split class keeps its id), so the class ids are
    // the states of the result. At the fixpoint, the signature of every state is the transition MTBDD of its class.
    assert(static_cast<u64>(next_fresh_eq_class_id) == eq_class_count);
    NFA result_nfa(dfa.vars, dfa.var_count, eq_class_count);
    State initial_state = *dfa.initial_states.begin();  // It is a DFA, therefore there is only one initial state
    result_nfa.initial_states.insert(eq_class_id_of_state[initial_state]);
    for (State final_state : dfa.final_states) result_nfa.final_states.insert(eq_class_id_of_state[final_state]);
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        State eq_class_id = eq_class_id_of_state[state];
        sylvan::MTBDD class_transitions = signature_of_state[state];
        if (class_transitions != sylvan::mtbdd_false && !result_nfa.transitions.contains(eq_class_id)) {
            sylvan::mtbdd_ref(class_transitions);
            result_nfa.transitions.emplace(eq_class_id, class_transitions);
        }
        sylvan::mtbdd_deref(class_transitions);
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
        NFA result(nfa.vars, nfa.var_count, 1, {}, {0});
        result.add_universal_transition(0, 0);
        return result;
    }

    if (nfa.final_states.size() == nfa.state_count) {

        NFA result(nfa.vars, nfa.var_count, 2, {1}, {0});

        result.add_universal_transition(0, 1);
        result.add_universal_transition(1, 1);
        return result;
    }

    NFA result_nfa = minimize_by_incremental_moore_refinement(nfa);
    PRINT_DEBUG("Result has #states=" << result_nfa.state_count);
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
