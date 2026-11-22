#ifndef AMAYA_BASE_H
#define AMAYA_BASE_H

#define DEBUG 0

#define INTERSECTION_DETECT_STATES_WITH_NO_POST 0
#define INTERSECTION_REMOVE_NONFINISHING_STATES 0

#include <chrono>
#include <functional>
#include <iostream>
#include <vector>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <string>

#include <inttypes.h>

#include <sylvan.h>

#include "interrupt.hpp"

#if DEBUG
#define PRINT_DEBUG(it) do { std::cerr << it << std::endl; } while (0)
#define PRINTF_DEBUG(...) do { fprintf(stderr, __VA_ARGS__); } while (0)
#else
#define PRINT_DEBUG(it)
#define PRINTF_DEBUG(...)
#endif


using std::set;
using std::unordered_map;

typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t  u8;

typedef int64_t s64;
typedef int32_t s32;
typedef int16_t s16;
typedef int8_t  s8;

typedef int64_t State;

// The new number of a removed state in the renumbering returned by NFA::remove_states.
const State REMOVED_STATE = -1;

/*
Instrumentation for the pad-closure fixpoint. Dumped to stderr at exit when AMAYA_PAD_STATS is set
in the environment; the counters are plain (non-atomic) adds done only from the driver loops (never
from inside a Lace task), so they do not perturb the measured work.
*/
struct Pad_Closure_Stats {
    u64 calls           = 0;
    u64 frontier_passes = 0;   // one pass = one sweep over every state's MTBDD
    u64 frontier_applies= 0;   // mtbdd_applyp calls made while computing the frontier
    u64 augment_applies = 0;   // mtbdd_applyp calls made while adding the pad transitions
    u64 states_seen     = 0;   // summed over calls, to report the average automaton size
    double frontier_seconds = 0.0;
    double augment_seconds  = 0.0;
};
extern Pad_Closure_Stats g_pad_closure_stats;


typedef std::vector<State> Macrostate;

struct Transition {
    State from;
    State to;
    std::vector<uint8_t> symbol;

    bool operator==(const Transition& other) const;
};
std::ostream& operator<<(std::ostream& output, const Transition& transition);

// @Todo: Make this an ordinary struct
class Transition_Destination_Set {
public:
    std::vector<State> destination_set;

    Transition_Destination_Set() {};
    Transition_Destination_Set(const Transition_Destination_Set &other);
    Transition_Destination_Set(std::vector<State>& destination_set);
    Transition_Destination_Set(std::vector<State>&& destination_set) : destination_set(destination_set) {};

    void print_dest_states();

    void insert_sorted(State state);
    void insert(State state);
    void sort();
    bool contains(State state) const;
};


enum NFA_Flags {
    NFA_FLAG_DETERMINISTIC = 0x01,
};


/*
The states of an NFA are 0, 1, ..., state_count() - 1. `transitions[state]` is the transition MTBDD of `state`
(mtbdd_false if it has no outgoing transitions), so the number of states is the size of `transitions`. Every
operation returns an NFA with this numbering: a state is numbered when it is created, and removing states
renumbers the remaining ones (NFA::remove_states).

The Python side uses an NFA also as a container of transitions while it assembles an automaton
(amaya/mtbdd_transitions.py:MTBDDTransitionFn). The states of the Python automaton are
range(state_count) as well (amaya/mtbdd_automatons.py:MTBDD_NFA.states); states that are added without
transitions are states without transitions here. A union shifts the states of its second operand while it
copies the transitions (MTBDDTransitionFn.union_of).
*/
struct NFA {
    set<State> final_states;
    set<State> initial_states;
    std::vector<sylvan::MTBDD> transitions;  // Indexed by state; every entry holds a reference
    u64 flags = 0u;

    sylvan::BDDSET vars;
    u64 var_count;

    NFA(sylvan::BDDSET vars = sylvan::mtbdd_set_empty(),
        u64 var_count = 0,
        u64 state_count = 0,
        std::set<State>&& final_states={},
        std::set<State>&& initial_states={}) : final_states(final_states), initial_states(initial_states), transitions(state_count, sylvan::mtbdd_false), vars(vars), var_count(var_count) {
        sylvan::mtbdd_ref(vars);
    };

    NFA(const NFA& other) : final_states(other.final_states), initial_states(other.initial_states), transitions(other.transitions), vars(other.vars), var_count(other.var_count) {
        sylvan::mtbdd_ref(vars);
        for (sylvan::MTBDD state_transitions : transitions) sylvan::mtbdd_ref(state_transitions);
    }

    // Takes over `other`'s states, transitions and the references it holds; `other` is left as an empty
    // NFA over no variables, holding no references. The Cython wrapper moves every NFA a backend
    // function returns into the heap-allocated NFA of its PyNFA (`move` in wrapper/base.pyx).
    NFA(NFA&& other) : final_states(std::move(other.final_states)),
                       initial_states(std::move(other.initial_states)), transitions(std::move(other.transitions)),
                       flags(other.flags), vars(other.vars), var_count(other.var_count) {
        other.release_into_empty_nfa();
    }

    NFA& operator=(NFA&& other) {
        if (this == &other) return *this;
        sylvan::mtbdd_deref(this->vars);
        for (sylvan::MTBDD state_transitions : this->transitions) sylvan::mtbdd_deref(state_transitions);

        this->initial_states = std::move(other.initial_states);
        this->final_states   = std::move(other.final_states);
        this->transitions    = std::move(other.transitions);
        this->flags          = other.flags;
        this->vars           = other.vars;
        this->var_count      = other.var_count;

        other.release_into_empty_nfa();
        return *this;
    }

    /** Forget the states, transitions and variables without dereferencing them; their references were moved out. */
    void release_into_empty_nfa() {
        initial_states.clear();
        final_states.clear();
        transitions.clear();
        flags = 0u;
        vars = sylvan::mtbdd_set_empty();
        var_count = 0;
    }

    NFA& operator=(const NFA& other) {
        sylvan::mtbdd_deref(this->vars);
        for (sylvan::MTBDD state_transitions : this->transitions) sylvan::mtbdd_deref(state_transitions);

        this->initial_states = other.initial_states;
        this->final_states   = other.final_states;
        this->vars           = other.vars;
        this->var_count      = other.var_count;
        this->transitions    = other.transitions;

        sylvan::mtbdd_ref(this->vars);
        for (sylvan::MTBDD state_transitions : this->transitions) sylvan::mtbdd_ref(state_transitions);
        return *this;
    }

    ~NFA() {
        sylvan::mtbdd_deref(vars);
        for (sylvan::MTBDD state_transitions : transitions) sylvan::mtbdd_deref(state_transitions);
    }

    u64 state_count() const {
        return transitions.size();
    }

    /** Set the number of states; added states have no transitions, removed ones release theirs. */
    void set_state_count(u64 new_state_count) {
        for (u64 state = new_state_count; state < transitions.size(); state++) sylvan::mtbdd_deref(transitions[state]);
        transitions.resize(new_state_count, sylvan::mtbdd_false);
    }

    /** Make `state` a state of this NFA by extending the numbering 0, ..., state_count() - 1 up to `state`. */
    void include_state(State state) {
        if (state < 0) throw std::invalid_argument("NFA states are non-negative integers");
        if (static_cast<u64>(state) >= transitions.size()) set_state_count(static_cast<u64>(state) + 1);
    }

    /** Create a new state without transitions, numbered state_count(). */
    State add_state() {
        transitions.push_back(sylvan::mtbdd_false);
        return static_cast<State>(transitions.size() - 1);
    }

    /** Replace the transitions of `state` (a state of this NFA) by `state_transitions`, taking over its reference. */
    void set_state_transitions(State state, sylvan::MTBDD state_transitions) {
        sylvan::mtbdd_deref(transitions[state]);
        transitions[state] = state_transitions;
    }

    // @Cleanup: Factor out the sylvan global configuration into a context struct
    void perform_pad_closure();

    /**
     * Existentially abstract `var` from every transition MTBDD (sylvan::mtbdd_abstract with
     * project_variable_away_abstract_op) and remove it from `vars`. Does not perform pad closure.
     */
    void project_variable_away(sylvan::BDDVAR var);

    void add_transition(State from, State to, u64 symbol, u64 quantified_bits_mask);
    void add_transition(State from, State to, u8* symbol);
    void add_transition(State from, State to, std::vector<u8>&& symbol);
    void add_universal_transition(State from, State to);

    std::string show_transitions() const;
    std::vector<Transition> get_symbolic_transitions_for_state(State state) const;
    std::vector<Transition> get_symbolic_transitions() const;
    void write_into_mata_format(std::ostream& output_stream) const;

    std::set<State> get_state_post(State state);
    // One (arbitrary) symbol per destination reachable from `state`, in time linear in the size of its MTBDD.
    std::vector<Transition> get_state_post_with_some_symbol(State state) const;

    /**
     * Depth-first search for a word leading from one of `initial_states` to one of `final_states`; the
     * state sets are passed in because the Python side holds the authoritative ones. Returns true and
     * writes the word (one 0/1 entry per track for every symbol) into `model` if one exists. The word
     * is nonempty: a final state is detected only when it is entered.
     *
     * The exploration order is that of `amaya/mtbdd_automatons.py:MTBDD_NFA.find_model`: initial
     * states are pushed in the given order, the stack is popped from the back, and the successors of a
     * state are taken in the order of `get_state_post_with_some_symbol`. If
     * `mark_states_reached_by_empty_word_as_visited` is false (integer solution domain), a popped
     * initial state reached by the empty word is not marked visited, so it can be pushed again with a
     * nonempty word.
     */
    bool find_model(const std::vector<State>& initial_states, const std::unordered_set<State>& final_states,
                    bool mark_states_reached_by_empty_word_as_visited, std::vector<std::vector<u8>>& model) const;

    /**
     * Remove `states_to_remove` and the transitions leading to them, and renumber the remaining states
     * to 0, ..., state_count() - 1 in their original order. Returns the new number of every old state, or
     * REMOVED_STATE.
     */
    std::vector<State> remove_states(const std::set<State>& states_to_remove);

    void add_state_final(State state) {
        this->include_state(state);
        this->final_states.insert(state);
    }

    void mark_state_final(State state) {
        this->final_states.insert(state);
    }
};


NFA compute_nfa_intersection(NFA& left, NFA& right);
void remove_nonfinishing_states(NFA& nfa);
/** is_reaching[state] holds iff a state of `states_to_reach` is reachable from `state` (by a possibly empty word). */
std::vector<bool> compute_states_reaching_set(const NFA& nfa, const std::set<State>& states_to_reach);
NFA determinize_nfa(NFA& nfa);

/*
The subset construction of determinize_nfa, with `prune_macrostate` (if not null) applied to every macrostate,
the initial one included, before it is looked up among the known macrostates. The result accepts the language
of `nfa` if pruning never changes the union of the languages of a macrostate's members.
*/
NFA determinize_nfa_with_macrostate_pruning(NFA& nfa, const std::function<void(Macrostate&)>* prune_macrostate);

NFA minimize_hopcroft(NFA& nfa);

/*
Removes useless states, merges simulation-equivalent states, prunes destinations strictly simulated by
another destination of the same transition, and removes unreachable states, using the maximal forward
direct simulation (see src/simulation_reduction.cpp). The result accepts the same language and is an
NFA, except for a deterministic `nfa`, which is minimized (a complete minimal DFA) if
`minimize_if_deterministic` is set and returned unchanged otherwise. With `max_states` > 0, an automaton with more states (after removing useless states) is returned
with only the useless states removed.
*/
NFA reduce_nfa_by_forward_simulation(NFA& nfa, u64 max_states, bool minimize_if_deterministic);

/*
reduce_nfa_by_forward_simulation (without minimization) followed by the subset construction, in which every
macrostate drops each member whose language is included in that of another member (by the simulation relation
computed during the reduction; of two simulation-equivalent members the larger state is dropped). The result is
a complete DFA accepting the language of `nfa`, in general not minimal. Without a relation (a deterministic
`nfa`, or more than `max_states` states), it is determinize_nfa of the reduced automaton.
*/
NFA determinize_nfa_pruned_by_simulation(NFA& nfa, u64 max_states);

void collect_reachable_states_from_mtbdd_leaves(sylvan::MTBDD root, std::set<State>& output);

/*
Renames the automaton's tracks (MTBDD variables) according to `renaming` (old var id -> new var id;
vars with no entry keep their id). The renaming must be order-preserving - if `old_a < old_b` among
the automaton's vars, then `renaming[old_a] < renaming[old_b]` must hold too (this is what MTBDD
canonicity requires, since a var's numeric id doubles as its level in the absence of dynamic variable
reordering). Violating this throws std::invalid_argument rather than producing a corrupt MTBDD.
*/
NFA rename_vars(NFA& nfa, const unordered_map<u32, u32>& renaming);


std::vector<struct Transition> nfa_unpack_transitions(struct NFA& nfa);
std::string transition_to_str(const struct Transition& transition);
bool transition_is_same_as(const struct Transition& transition_a, const struct Transition& transition_b);

template<typename T>
std::ostream& operator<<(std::ostream& output, const std::set<T>& set) {
    output << "{";
    if (!set.empty()) {
        auto set_it = set.begin();
        output << *set_it;
        ++set_it;
        for (; set_it != set.end(); ++set_it) output << ", " << *set_it;
    }
    output << "}";
    return output;
}

template<typename T>
std::ostream& operator<<(std::ostream& output, const std::vector<T>& arr) {
    output << "[";
    if (!arr.empty()) {
        auto arr_it = arr.begin();
        output << *arr_it;
        ++arr_it;
        for (; arr_it != arr.end(); ++arr_it) output << ", " << *arr_it;
    }
    output << "]";
    return output;
}

std::ostream& operator<<(std::ostream& output, const NFA& nfa);

template <>
struct std::hash<Macrostate> {
    std::size_t operator() (const Macrostate& macrostate) const {
        std::size_t hash = 0;
        for (auto state: macrostate) {
            std::size_t atom_val_hash = std::hash<State>{}(state);
            hash = hash + 0x9e3779b9 + (atom_val_hash << 6) + (atom_val_hash >> 2);
        }
        return hash;
    }
};

template <typename InputIterator1, typename ReverseInputIterator1, typename InputIterator2, typename ReverseInputIterator2>
bool is_set_intersection_empty(InputIterator1 left_begin, ReverseInputIterator1 left_rbegin, InputIterator1 left_end,
                               InputIterator2 right_begin, ReverseInputIterator2 right_rbegin, InputIterator2 right_end) {

    if (left_begin == left_end || right_begin == right_end) return true;
    if (*left_begin > *right_rbegin || *right_begin > *left_rbegin) return true;

    while (left_begin != left_end && right_begin != right_end) {
        if (*left_begin == *right_begin) return false;
        else if (*left_begin < *right_begin) ++left_begin;
        else ++right_begin;
    }

    return true;
}

template <typename T>
bool is_set_intersection_empty(const std::vector<T>& left, const std::vector<T>& right) {
    return is_set_intersection_empty(left.begin(), left.rbegin(), left.end(), right.begin(), right.rbegin(), right.end());
}

template <typename T>
void in_place_set_difference(std::set<T>& left, const std::set<T>& right) {
    auto left_it = left.begin();
    auto right_it = right.begin();

    while (left_it != left.end() && right_it != right.end()) {
        if (*left_it < *right_it) {
            ++left_it;
        } else if (*right_it < *left_it) {
            ++right_it;
        } else {
            left_it = left.erase(left_it);
            ++right_it;
        }
    }
}

inline std::size_t hash_combine(std::size_t hash1, std::size_t hash2) {
    return hash1 + 0x9e3779b9 + (hash2 << 6) + (hash2 >> 2);
}

template <typename T>
std::size_t hash_vector(const std::vector<T>& arr, std::size_t seed) {
    std::size_t hash = seed;
    for (u64 i = 0; i < arr.size(); i++) {
        std::size_t item_hash = std::hash<T>{}(arr[i]);
        hash = hash_combine(hash, item_hash);
    }
    return hash;
}

const char* bool_into_yes_no(bool it);

/**
 * The bound on x implied by `coef*x <= bound`: floor(bound/coef) for coef > 0 (an upper bound) and
 * ceil(bound/coef) for coef < 0 (a lower bound).
 */
inline
s64 div_bound_by_coef(s64 bound, s64 coef) {
    s64 d = bound / coef;  // Truncates towards zero
    s64 m = bound % coef;  // Has the sign of `bound`; nonzero when the division is inexact
    // For bound >= 0 truncation already rounds in the required direction (down for coef > 0, up for
    // coef < 0). An inexact division with bound < 0 needs a correction:
    // 1) lower bound (coef < 0): -2x <= -3  ->  x >= 3/2,   truncation gives 1,  ceil is 2  -> add 1
    // 2) upper bound (coef > 0):  2x <= -3  ->  x <= -3/2,  truncation gives -1, floor is -2 -> subtract 1
    if (m < 0) d += (coef < 0) ? 1 : -1;
    return d;
}

std::vector<Transition> unpack_mtbdd_symbolic(sylvan::MTBDD bdd, State origin_state, sylvan::BDDSET support_vars, u64 support_size);

struct Measure_Block_Exec_Time {
    std::chrono::steady_clock::time_point start;
    std::string block_name;
    explicit Measure_Block_Exec_Time(const std::string& block_name) : block_name(block_name) {
        start = std::chrono::steady_clock::now();
    }

    Measure_Block_Exec_Time() = delete;
    Measure_Block_Exec_Time(Measure_Block_Exec_Time&& other) = delete;
    Measure_Block_Exec_Time(const Measure_Block_Exec_Time& other) = delete;

    ~Measure_Block_Exec_Time() {
        auto end = std::chrono::steady_clock::now();
        std::cout << this->block_name << " took "
                  << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()
                  << "[µs]" << std::endl;
    }
};

#endif
