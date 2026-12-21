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

1. Useless states: remove the states from which no final state is reachable (`remove_nonfinishing_states`).
2. Bisimulation: merge every class of bisimilar states into one state (`quotient_by_bisimulation`).
   - The classes are computed by partition refinement, without building the relation.
   - The quotient is the input of the simulation, whose computation is quadratic in the number of states.
3. Simulation: compute the relation over the states of the quotient (`compute_forward_simulation`).
4. Pruned subset construction (`determinize_nfa_with_macrostate_pruning`). Every macrostate
   - replaces each member by the smallest state simulation-equivalent to it, then
   - drops each member `p` for which another member `q` has `p < q` (strictly).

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

struct Simulation_Context {
    const Simulation_Relation& relation;

    bool is_state_simulated(State smaller, State larger) const {
        if (smaller == larger) return true;
        return relation.contains(smaller, larger);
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

/*
Refines the relation in passes over the pairs it still contains, removing a pair as soon as it fails
the check against the current relation, until a pass removes nothing. Every removal is justified by
the relation at the time of the removal, which contains the maximal simulation, so the fixpoint is
the maximal simulation.
*/
static Simulation_Relation compute_forward_simulation(const NFA& nfa) {
    const u64 state_count = nfa.state_count();
    Simulation_Relation relation(state_count);

    std::vector<bool> is_final(state_count);
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        is_final[state] = nfa.final_states.contains(state);
    }
    for (u64 smaller = 0; smaller < state_count; smaller++) {
        for (u64 larger = 0; larger < state_count; larger++) {
            if (!is_final[smaller] || is_final[larger]) relation.insert(smaller, larger);
        }
    }

    Simulation_Context ctx = {.relation = relation};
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
                    if (!ctx.is_transition_mtbdd_simulated(nfa.transitions[smaller], nfa.transitions[larger])) {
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
    for (MTBDD state_transitions : nfa.transitions) {
        collect_largest_destination_set_size_rec(state_transitions, visited, largest_destination_set_size);
        if (largest_destination_set_size > 1) return false;
    }
    return true;
}

/* Maps every destination of a leaf through `destination_map` (indexed by state), removing duplicates. */
struct Destination_Map_Info {
    const std::vector<State>* destination_map;
};

TASK_DECL_2(MTBDD, map_destinations_op, MTBDD, size_t);
TASK_IMPL_2(MTBDD, map_destinations_op, MTBDD, dd, size_t, param) {
    if (dd == sylvan::mtbdd_false) return sylvan::mtbdd_false;
    if (!sylvan::mtbdd_isleaf(dd)) return sylvan::mtbdd_invalid;
    auto info = reinterpret_cast<const Destination_Map_Info*>(param);
    auto leaf_contents = reinterpret_cast<Transition_Destination_Set*>(sylvan::mtbdd_getvalue(dd));
    std::vector<State> mapped_destinations;
    for (State destination : leaf_contents->destination_set) mapped_destinations.push_back((*info->destination_map)[destination]);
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
block becomes one state of the quotient; the quotient numbers the blocks 0, ..., block_count - 1 in the order
of their smallest states. Bisimilar states are simulation-equivalent, so the quotient is a valid input to the
simulation pruning.
*/
static NFA quotient_by_bisimulation(const NFA& nfa) {
    LACE_ME;
    const u64 state_count = nfa.state_count();
    std::vector<State> block_of_state(state_count);  // the smallest state of the block
    State smallest_final = -1, smallest_nonfinal = -1;
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        State& smallest = nfa.final_states.contains(state) ? smallest_final : smallest_nonfinal;
        if (smallest < 0) smallest = state;
        block_of_state[state] = smallest;
    }
    u64 block_count = (smallest_final >= 0) + (smallest_nonfinal >= 0);

    std::vector<State> refined_block_of_state(state_count);
    while (true) {
        AMAYA_CHECK_INTERRUPT();
        Destination_Map_Info info = {.destination_map = &block_of_state};
        const u64 operation_id = get_next_operation_id();
        std::unordered_map<std::pair<State, MTBDD>, State, Hash_Block_Signature> block_of_signature;
        u64 pushed_signature_count = 0;
        for (State state = 0; state < static_cast<State>(state_count); state++) {  // increasing, so the first state of a refined block is its smallest
            using namespace sylvan;  // mtbdd_uapplyp is a macro
            MTBDD signature = mtbdd_uapplyp(nfa.transitions[state], TASK(map_destinations_op), operation_id,
                                            reinterpret_cast<size_t>(&info));
            mtbdd_refs_push(signature);
            pushed_signature_count++;
            State block = block_of_state[state];
            auto [block_entry, was_inserted] = block_of_signature.emplace(std::make_pair(block, signature), state);
            refined_block_of_state[state] = block_entry->second;
        }
        sylvan::mtbdd_refs_pop(pushed_signature_count);
        bool is_stable = block_of_signature.size() == block_count;
        block_count = block_of_signature.size();
        block_of_state.swap(refined_block_of_state);
        if (is_stable) break;
    }

    // The smallest state of a block precedes the other states of the block, so it is numbered first.
    std::vector<State> quotient_state_of_state(state_count);
    State next_quotient_state = 0;
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        State block = block_of_state[state];
        bool is_smallest_state_of_block = (block == state);
        if (is_smallest_state_of_block) {
            quotient_state_of_state[state] = next_quotient_state;
            next_quotient_state += 1;
        } else {
            quotient_state_of_state[state] = quotient_state_of_state[block];
        }
    }

    NFA quotient(nfa.vars, nfa.var_count, block_count);
    for (State initial_state : nfa.initial_states) quotient.initial_states.insert(quotient_state_of_state[initial_state]);
    Destination_Map_Info info = {.destination_map = &quotient_state_of_state};
    const u64 operation_id = get_next_operation_id();
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        State block = block_of_state[state];
        if (block != state) continue;
        State quotient_state = quotient_state_of_state[state];
        if (nfa.final_states.contains(state)) quotient.final_states.insert(quotient_state);
        using namespace sylvan;
        MTBDD mapped_transitions = mtbdd_uapplyp(nfa.transitions[state], TASK(map_destinations_op), operation_id,
                                                 reinterpret_cast<size_t>(&info));
        mtbdd_ref(mapped_transitions);
        quotient.transitions[quotient_state] = mapped_transitions;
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
        NFA empty_language_nfa(nfa.vars, nfa.var_count, 1, {}, {0});
        return determinize_nfa(empty_language_nfa);
    }
    if (max_states > 0 && useful_nfa.state_count() > max_states) return determinize_nfa(useful_nfa);

    // The relation compares pairs of states; merging bisimilar states first is cheap and shrinks it.
    NFA bisimulation_quotient = quotient_by_bisimulation(useful_nfa);

    Simulation_Relation relation = compute_forward_simulation(bisimulation_quotient);

    // States are visited in increasing order, so every class is represented by its smallest state.
    const u64 state_count = bisimulation_quotient.state_count();
    const State no_representative = static_cast<State>(state_count);
    std::vector<State> representative_of_state(state_count, no_representative);
    for (State state = 0; state < static_cast<State>(state_count); state++) {
        bool has_representative = (representative_of_state[state] != no_representative);
        if (has_representative) continue;
        representative_of_state[state] = state;
        for (State other_state = state + 1; other_state < static_cast<State>(state_count); other_state++) {
            bool has_other_state_representative = (representative_of_state[other_state] != no_representative);
            bool is_other_state_simulating = relation.contains(state, other_state);
            bool is_other_state_simulated = relation.contains(other_state, state);
            if (!has_other_state_representative && is_other_state_simulating && is_other_state_simulated) {
                representative_of_state[other_state] = state;
            }
        }
    }

    std::function<void(Macrostate&)> prune_macrostate = [&](Macrostate& macrostate) {
        // Every member is a state of bisimulation_quotient.
        Macrostate representatives;
        for (State member : macrostate) representatives.push_back(representative_of_state[member]);
        std::sort(representatives.begin(), representatives.end());
        representatives.erase(std::unique(representatives.begin(), representatives.end()), representatives.end());

        // Distinct representatives are not simulation-equivalent, so `representative <= other_representative` is strict.
        Macrostate kept_members;
        for (State representative : representatives) {
            bool is_strictly_simulated = false;
            for (State other_representative : representatives) {
                bool is_other_representative = (other_representative != representative);
                bool is_simulated_by_other = relation.contains(representative, other_representative);
                if (is_other_representative && is_simulated_by_other) {
                    is_strictly_simulated = true;
                    break;
                }
            }
            if (!is_strictly_simulated) kept_members.push_back(representative);
        }
        macrostate.swap(kept_members);
    };
    return determinize_nfa_with_macrostate_pruning(bisimulation_quotient, &prune_macrostate);
}
