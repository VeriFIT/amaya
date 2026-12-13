#include "../include/base.hpp"
#include "../include/custom_leaf.hpp"
#include "../include/operations.hpp"
#include "../include/sylvan-extra.h"

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

using sylvan::MTBDD;

/*
Subset construction with macrostates pruned by the maximal forward direct simulation `<=` (Bustan and
Grumberg; the pruning is that of Mayr and Clemente, "Advanced automata minimization", POPL 2013):

    p <= q  iff  (p final implies q final) and for every symbol a and every a-successor p' of p
                 there is an a-successor q' of q with p' <= q'.

Every state `q` with `p <= q` accepts a superset of the words `p` accepts. `determinize_nfa_pruned_by_simulation`
applies, in this order:

| Step                       | Effect                                                                                                                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| useless states             | remove states from which no final state is reachable (`remove_nonfinishing_states`)                                                                                                                                |
| bisimulation               | merge every class of bisimilar states into its smallest state (`quotient_by_bisimulation`); computed by partition refinement without the relation, it shrinks the input of the quadratic simulation                |
| simulation                 | compute the relation over the states of the quotient (`compute_forward_simulation`)                                                                                                                                |
| pruned subset construction | `determinize_nfa_with_macrostate_pruning`; every macrostate replaces each member by the smallest state simulation-equivalent to it, then drops each member `p` for which another member `q` has `p < q` (strictly) |

The pruning does not change the union of the languages of a macrostate's members, so the DFA accepts the
language of the input. Replacing a member by its class representative gives the macrostates the subset
construction of the quotient by simulation equivalence would produce, without building the quotient's
transition MTBDDs. Every dropped member is simulated by a kept member, and the relation is transitive, so
pruning the destination sets of transitions before the subset construction would not change the pruned
macrostates; it is not done.

A deterministic input (at most one initial state and one destination per state and symbol) has macrostates
with at most one member and is passed to `determinize_nfa` directly.

The relation is a bit matrix over the states, refined downwards from `p final implies q final` until
it is a fixpoint (`compute_forward_simulation`). A pair is checked by
`Simulation_Context::is_transition_mtbdd_simulated`, a joint
traversal of the two transition MTBDDs that compares the destination sets at every pair of leaves,
so no MTBDD is built while the relation is computed. The matrix has |Q|^2 bits and every pass
checks every pair still in the relation; automata with more than `max_states` states (after removing useless
states) skip the relation and are determinized without pruning.
*/

struct Simulation_Relation {
    u64 state_count;
    u64 words_per_row;
    std::vector<u64> bits;

    explicit Simulation_Relation(u64 state_count)
        : state_count(state_count), words_per_row((state_count + 63) / 64), bits(state_count * ((state_count + 63) / 64), 0) {}

    bool contains(u64 smaller, u64 larger) const {
        return (bits[smaller * words_per_row + larger / 64] >> (larger % 64)) & 1u;
    }

    void insert(u64 smaller, u64 larger) {
        bits[smaller * words_per_row + larger / 64] |= (1ull << (larger % 64));
    }

    void remove(u64 smaller, u64 larger) {
        bits[smaller * words_per_row + larger / 64] &= ~(1ull << (larger % 64));
    }
};

/*
Dense indices of states. State numbers are usually close to 0..|Q|-1, so the index is a vector lookup
over the span of state numbers when the span is at most `MAX_SPAN_PER_STATE` times |Q|, and a hash map
lookup otherwise. A state outside the automaton has index -1.
*/
struct State_Indexer {
    static constexpr u64 MAX_SPAN_PER_STATE = 16;
    State smallest_state = 0;
    std::vector<s64> index_of_state_offset;
    std::unordered_map<State, u64> index_of_state;

    explicit State_Indexer(const std::vector<State>& state_of_index) {
        if (state_of_index.empty()) return;
        smallest_state = state_of_index.front();
        u64 span = static_cast<u64>(state_of_index.back() - smallest_state) + 1;
        if (span <= MAX_SPAN_PER_STATE * state_of_index.size()) {
            index_of_state_offset.assign(span, -1);
            for (u64 index = 0; index < state_of_index.size(); index++) {
                index_of_state_offset[state_of_index[index] - smallest_state] = static_cast<s64>(index);
            }
        } else {
            for (u64 index = 0; index < state_of_index.size(); index++) index_of_state[state_of_index[index]] = index;
        }
    }

    s64 get_index(State state) const {
        if (!index_of_state_offset.empty()) {
            if (state < smallest_state || static_cast<u64>(state - smallest_state) >= index_of_state_offset.size()) return -1;
            return index_of_state_offset[state - smallest_state];
        }
        auto index_it = index_of_state.find(state);
        return index_it == index_of_state.end() ? -1 : static_cast<s64>(index_it->second);
    }
};

struct Simulation_Context {
    const State_Indexer& state_indexer;
    const Simulation_Relation& relation;

    bool is_state_simulated(State smaller, State larger) const {
        if (smaller == larger) return true;
        s64 smaller_index = state_indexer.get_index(smaller);
        s64 larger_index  = state_indexer.get_index(larger);
        if (smaller_index < 0 || larger_index < 0) return false;
        return relation.contains(smaller_index, larger_index);
    }

    bool is_destination_set_simulated(const Transition_Destination_Set& smaller, const Transition_Destination_Set& larger) const {
        for (State smaller_destination : smaller.destination_set) {
            if (std::binary_search(larger.destination_set.begin(), larger.destination_set.end(), smaller_destination)) {
                continue;
            }
            bool is_matched = false;
            for (State larger_destination : larger.destination_set) {
                if (is_state_simulated(smaller_destination, larger_destination)) {
                    is_matched = true;
                    break;
                }
            }
            if (!is_matched) return false;
        }
        return true;
    }

    /*
    Whether for every symbol, every destination of `smaller` is simulated by some destination of
    `larger`; `mtbdd_false` is the empty destination set. The traversal visits at most one pair of
    nodes per path, and transition MTBDDs have one level per track.
    */
    bool is_transition_mtbdd_simulated(MTBDD smaller, MTBDD larger) const {
        if (smaller == sylvan::mtbdd_false || smaller == larger) return true;

        bool is_smaller_leaf = sylvan::mtbdd_isleaf(smaller);
        bool is_larger_leaf  = larger == sylvan::mtbdd_false || sylvan::mtbdd_isleaf(larger);
        if (is_smaller_leaf && is_larger_leaf) {
            auto smaller_leaf = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(smaller));
            if (larger == sylvan::mtbdd_false) return smaller_leaf->destination_set.empty();
            auto larger_leaf = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(larger));
            return is_destination_set_simulated(*smaller_leaf, *larger_leaf);
        }

        u32 smaller_var = is_smaller_leaf ? UINT32_MAX : sylvan::mtbdd_getvar(smaller);
        u32 larger_var  = is_larger_leaf  ? UINT32_MAX : sylvan::mtbdd_getvar(larger);
        u32 top_var = std::min(smaller_var, larger_var);
        MTBDD smaller_low  = smaller_var == top_var ? sylvan::mtbdd_getlow(smaller)  : smaller;
        MTBDD smaller_high = smaller_var == top_var ? sylvan::mtbdd_gethigh(smaller) : smaller;
        MTBDD larger_low   = larger_var  == top_var ? sylvan::mtbdd_getlow(larger)   : larger;
        MTBDD larger_high  = larger_var  == top_var ? sylvan::mtbdd_gethigh(larger)  : larger;
        return is_transition_mtbdd_simulated(smaller_low, larger_low)
               && is_transition_mtbdd_simulated(smaller_high, larger_high);
    }
};

static MTBDD get_transitions_of_state(const NFA& nfa, State state) {
    auto transitions_it = nfa.transitions.find(state);
    return transitions_it == nfa.transitions.end() ? sylvan::mtbdd_false : transitions_it->second;
}

/*
Refines the relation in passes over the pairs it still contains, removing a pair as soon as it fails
the check against the current relation, until a pass removes nothing. Every removal is justified by
the relation at the time of the removal, which contains the maximal simulation, so the fixpoint is
the maximal simulation.
*/
static Simulation_Relation compute_forward_simulation(const NFA& nfa, const std::vector<State>& state_of_index,
                                                      const State_Indexer& state_indexer) {
    const u64 state_count = state_of_index.size();
    Simulation_Relation relation(state_count);

    std::vector<bool> is_final(state_count);
    std::vector<MTBDD> transitions_of_index(state_count);
    for (u64 index = 0; index < state_count; index++) {
        is_final[index] = nfa.final_states.contains(state_of_index[index]);
        transitions_of_index[index] = get_transitions_of_state(nfa, state_of_index[index]);
    }
    for (u64 smaller = 0; smaller < state_count; smaller++) {
        for (u64 larger = 0; larger < state_count; larger++) {
            if (!is_final[smaller] || is_final[larger]) relation.insert(smaller, larger);
        }
    }

    Simulation_Context ctx = {.state_indexer = state_indexer, .relation = relation};
    u64 checked_pair_count = 0;
    bool was_relation_refined = true;
    while (was_relation_refined) {
        was_relation_refined = false;
        for (u64 smaller = 0; smaller < state_count; smaller++) {
            for (u64 word_index = 0; word_index < relation.words_per_row; word_index++) {
                u64 word = relation.bits[smaller * relation.words_per_row + word_index];
                while (word) {
                    u64 larger = word_index * 64 + __builtin_ctzll(word);
                    word &= word - 1;
                    if (larger == smaller) continue;
                    if ((++checked_pair_count & 0xFFF) == 0) AMAYA_CHECK_INTERRUPT();
                    if (!ctx.is_transition_mtbdd_simulated(transitions_of_index[smaller], transitions_of_index[larger])) {
                        relation.remove(smaller, larger);
                        was_relation_refined = true;
                    }
                }
            }
        }
    }
    return relation;
}

static void collect_largest_destination_set_size_rec(MTBDD node, std::unordered_set<MTBDD>& visited, u64& largest_size) {
    if (node == sylvan::mtbdd_false || !visited.insert(node).second) return;
    if (sylvan::mtbdd_isleaf(node)) {
        auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(node));
        largest_size = std::max(largest_size, static_cast<u64>(leaf_contents->destination_set.size()));
        return;
    }
    collect_largest_destination_set_size_rec(sylvan::mtbdd_getlow(node), visited, largest_size);
    collect_largest_destination_set_size_rec(sylvan::mtbdd_gethigh(node), visited, largest_size);
}

/* Whether `nfa` has at most one initial state and at most one destination per state and symbol. */
static bool is_nfa_deterministic(const NFA& nfa) {
    if (nfa.initial_states.size() > 1) return false;
    std::unordered_set<MTBDD> visited;
    u64 largest_destination_set_size = 0;
    for (auto& [state, transitions] : nfa.transitions) {
        collect_largest_destination_set_size_rec(transitions, visited, largest_destination_set_size);
        if (largest_destination_set_size > 1) return false;
    }
    return true;
}

/* Maps every destination of a leaf through `destination_map` (state -> state), removing duplicates. */
struct Destination_Map_Info {
    const std::unordered_map<State, State>* destination_map;
};

TASK_DECL_2(MTBDD, map_destinations_op, MTBDD, size_t);
TASK_IMPL_2(MTBDD, map_destinations_op, MTBDD, dd, size_t, param) {
    if (dd == sylvan::mtbdd_false) return sylvan::mtbdd_false;
    if (!sylvan::mtbdd_isleaf(dd)) return sylvan::mtbdd_invalid;
    auto info = reinterpret_cast<const Destination_Map_Info*>(param);
    auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(dd));
    std::vector<State> mapped_destinations;
    for (State destination : leaf_contents->destination_set) mapped_destinations.push_back(info->destination_map->at(destination));
    std::sort(mapped_destinations.begin(), mapped_destinations.end());
    mapped_destinations.erase(std::unique(mapped_destinations.begin(), mapped_destinations.end()), mapped_destinations.end());
    if (mapped_destinations.empty()) return sylvan::mtbdd_false;
    Transition_Destination_Set mapped_leaf_contents(std::move(mapped_destinations));
    return make_set_leaf(&mapped_leaf_contents);
}

struct Hash_Block_Signature {
    size_t operator()(const std::pair<State, MTBDD>& signature) const {
        return std::hash<u64>()(static_cast<u64>(signature.first) * 0x9E3779B97F4A7C15ull ^ signature.second);
    }
};

/*
The quotient of `nfa` by its maximal bisimulation, computed by signature refinement: starting from the
partition into final and nonfinal states, a state's signature is its block together with its transition
MTBDD with every destination replaced by the smallest state of the destination's block (MTBDDs are
canonical, so equal signatures are equal handles); blocks are refined until their number is stable. Every
block is merged into its smallest state. Bisimilar states are simulation-equivalent, so the quotient
is a valid input to the simulation pruning.
*/
static NFA quotient_by_bisimulation(const NFA& nfa) {
    LACE_ME;
    std::vector<State> states(nfa.states.begin(), nfa.states.end());
    std::unordered_map<State, State> block_of_state;  // the smallest state of the block
    State smallest_final = -1, smallest_nonfinal = -1;
    for (State state : states) {
        State& smallest = nfa.final_states.contains(state) ? smallest_final : smallest_nonfinal;
        if (smallest < 0) smallest = state;
        block_of_state[state] = smallest;
    }
    u64 block_count = (smallest_final >= 0) + (smallest_nonfinal >= 0);

    while (true) {
        AMAYA_CHECK_INTERRUPT();
        Destination_Map_Info info = {.destination_map = &block_of_state};
        const u64 operation_id = get_next_operation_id();
        std::unordered_map<std::pair<State, MTBDD>, State, Hash_Block_Signature> block_of_signature;
        std::unordered_map<State, State> refined_block_of_state;
        u64 pushed_signature_count = 0;
        for (State state : states) {  // increasing, so the first state of a refined block is its smallest
            using namespace sylvan;  // mtbdd_uapplyp is a macro
            MTBDD signature = mtbdd_uapplyp(get_transitions_of_state(nfa, state), TASK(map_destinations_op), operation_id,
                                            reinterpret_cast<size_t>(&info));
            mtbdd_refs_push(signature);
            pushed_signature_count++;
            auto [block_entry, was_inserted] = block_of_signature.emplace(std::make_pair(block_of_state.at(state), signature), state);
            refined_block_of_state[state] = block_entry->second;
        }
        sylvan::mtbdd_refs_pop(pushed_signature_count);
        bool is_stable = block_of_signature.size() == block_count;
        block_count = block_of_signature.size();
        block_of_state = std::move(refined_block_of_state);
        if (is_stable) break;
    }

    NFA quotient(nfa.vars, nfa.var_count);
    for (State initial_state : nfa.initial_states) quotient.initial_states.insert(block_of_state.at(initial_state));
    Destination_Map_Info info = {.destination_map = &block_of_state};
    const u64 operation_id = get_next_operation_id();
    for (State state : states) {
        if (block_of_state.at(state) != state) continue;
        quotient.states.insert(state);
        if (nfa.final_states.contains(state)) quotient.final_states.insert(state);
        using namespace sylvan;
        MTBDD mapped_transitions = mtbdd_uapplyp(get_transitions_of_state(nfa, state), TASK(map_destinations_op), operation_id,
                                                 reinterpret_cast<size_t>(&info));
        if (mapped_transitions != mtbdd_false) {
            mtbdd_ref(mapped_transitions);
            quotient.transitions[state] = mapped_transitions;
        }
    }
    return quotient;
}

NFA determinize_nfa_pruned_by_simulation(NFA& nfa, u64 max_states) {
    LACE_ME;
    Interrupt_Guard interrupt_guard;

    if (is_nfa_deterministic(nfa)) return determinize_nfa(nfa);

    NFA useful_nfa(nfa);
    remove_nonfinishing_states(useful_nfa);
    if (useful_nfa.initial_states.empty()) {
        // No initial state reaches a final state: the empty language, as one initial nonfinal state.
        NFA empty_language_nfa(nfa.vars, nfa.var_count, {0}, {}, {0});
        return determinize_nfa(empty_language_nfa);
    }
    if (max_states > 0 && useful_nfa.states.size() > max_states) return determinize_nfa(useful_nfa);

    // The relation compares pairs of states; merging bisimilar states first is cheap and shrinks it.
    NFA bisimulation_quotient = quotient_by_bisimulation(useful_nfa);

    std::vector<State> state_of_index(bisimulation_quotient.states.begin(), bisimulation_quotient.states.end());
    State_Indexer state_indexer(state_of_index);
    Simulation_Relation relation = compute_forward_simulation(bisimulation_quotient, state_of_index, state_indexer);

    // Indices are visited in increasing order, so every class is represented by its smallest state.
    const u64 state_count = state_of_index.size();
    std::vector<u64> representative_index_of_index(state_count, state_count);
    for (u64 index = 0; index < state_count; index++) {
        if (representative_index_of_index[index] != state_count) continue;
        representative_index_of_index[index] = index;
        for (u64 other_index = index + 1; other_index < state_count; other_index++) {
            if (representative_index_of_index[other_index] == state_count
                && relation.contains(index, other_index) && relation.contains(other_index, index)) {
                representative_index_of_index[other_index] = index;
            }
        }
    }

    std::vector<u64> representative_indices;
    std::function<void(Macrostate&)> prune_macrostate = [&](Macrostate& macrostate) {
        // Every member is a state of bisimulation_quotient, so every member has an index.
        representative_indices.clear();
        for (State member : macrostate) {
            representative_indices.push_back(representative_index_of_index[state_indexer.get_index(member)]);
        }
        // state_of_index is increasing, so the kept members stay sorted.
        std::sort(representative_indices.begin(), representative_indices.end());
        representative_indices.erase(std::unique(representative_indices.begin(), representative_indices.end()),
                                     representative_indices.end());

        // Distinct representatives are not simulation-equivalent, so `index <= other_index` is strict.
        Macrostate kept_members;
        for (u64 index : representative_indices) {
            bool is_strictly_simulated = false;
            for (u64 other_index : representative_indices) {
                if (other_index != index && relation.contains(index, other_index)) {
                    is_strictly_simulated = true;
                    break;
                }
            }
            if (!is_strictly_simulated) kept_members.push_back(state_of_index[index]);
        }
        macrostate.swap(kept_members);
    };
    return determinize_nfa_with_macrostate_pruning(bisimulation_quotient, &prune_macrostate);
}
