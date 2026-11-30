from amaya.preprocessing.theory_reasoning import Asserted_Model_Properties, Variable_Use_Info, remove_atoms_satisfied_by_unconstrained_vars, scan_variable_use, simplify_formula_using_model_properties
from amaya.relations_structures import (
    AST_Connective,
    AST_Negation,
    BoolLiteral,
    Congruence,
    Connective_Type,
    Relation,
    Var,
    format_formula,
    pprint_formula
)
from amaya import dsl


def test_simple_bool_simplification():
    formula = AST_Connective(
        referenced_vars=(),
        type=Connective_Type.AND,
        children=(
            Var(id=1),
            AST_Negation(referenced_vars=(), child=Var(id=1))
        )
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    expected_result = BoolLiteral(False)

    assert simplified_formula == expected_result


def test_simple_arith_simplification():
    formula = AST_Connective(
        referenced_vars=(),
        type=Connective_Type.AND,
        children=(
            Relation(vars=[Var(1), Var(2)], coefs=[1, -1], rhs=0, predicate_symbol='='),
            AST_Negation(
                referenced_vars=(),
                child=Relation(vars=[Var(1), Var(2)], coefs=[1, -1], rhs=0, predicate_symbol='=')
            )
        )
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    expected_result = BoolLiteral(False)

    assert simplified_formula == expected_result


def test_simple_bool_simplification_2():
    formula = dsl._and(
        Var(id=1),
        dsl._or(
            dsl._neg( Var(1) ),
            Var(2),
        )
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    expected_result = AST_Connective(
        referenced_vars=(),
        type=Connective_Type.AND,
        children=(Var(1), Var(2))
    )

    assert simplified_formula == expected_result


def test_real_simplification():
    """
    Fragment to simplify from a real formula 
    """

    '''
    and
       +1.Var(id=1) -1.Var(id=2) = 0                              
       exists (Var(id=3))                                  
            and                                            
               or                                          
                  and                                      
                     Var(id=4)                             
                     NOT                                   
                        -1.Var(id=1) +1.Var(id=2) = 0    
                  -1.Var(id=5) +1.Var(id=6) = 0            
               exists (Var(id=29))                         
                    NOT
                        -1.Var(id=5) +1.Var(id=6) = 0            

                    |
             (theory reasoning)
                    |
                    V
   and
       +1.Var(id=1) -1.Var(id=2) = 0                              
       exists (Var(id=3))                                  
            and                                            
               or                                          
                  and                                      
                     Var(id=4)                             
                     NOT                                   
                        TRUE
                  -1.Var(id=5) +1.Var(id=6) = 0            
               exists (Var(id=29))                         
                    NOT
                        -1.Var(id=5) +1.Var(id=6) = 0            

                    |
             (Bool reasoning)
                    |
                    V

    and
       +1.Var(id=1) -1.Var(id=2) = 0                              
       exists (Var(id=3))                                  
            and                                            
              -1.Var(id=5) +1.Var(id=6) = 0            
               exists (Var(id=29))                         
                    NOT
                        -1.Var(id=5) +1.Var(id=6) = 0          
                    |
             (Repeat the same (T+Bool reasoning))
                    |
                    V

    and
       +1.Var(id=1) -1.Var(id=2) = 0                              
       exists (Var(id=3))                                  
           FALSE


    '''

    eq_1 = dsl._eq([(1, Var(id=1)), (-1, Var(id=2))], 0) 
    eq_2 = dsl._eq([(1, Var(id=5)), (-1, Var(id=6))], 0)

    formula = dsl._and(
        eq_1,
        dsl._exists(
            (Var(id=3), ),
            dsl._and(
                dsl._or(
                    dsl._and(
                        Var(id=4),
                        dsl._neg( eq_1 )
                    ),
                    eq_2
                ),
                dsl._exists(
                    (Var(id=7), ),
                    dsl._neg(eq_2)
                )
            )
        )
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)
    pprint_formula(simplified_formula)
    # TODO: write assertions


def test_simplify_on_asserted_bools():
    '''
    and
        Var(id=22)
        NOT
            Var(id=22)
            |
            |
            V
    FALSE
    '''
    formula = dsl._and(
        Var(id=1),
        dsl._neg(Var(id=1))
    )
    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    expected_formula = BoolLiteral(False)

    assert simplified_formula == expected_formula


def test_model_assertions_leakage():
    """
    Check whether assertion stacks are inserted correctly. 
    """
    pass  # TODO


def test_simplify_on_unconstrained_vars():
    '''
    exists (Var(id=1))
        and
           -1.Var(id=2) +1.Var(id=1) = 0
          or
             Var(id=3)
             NOT
                -1.Var(id=4) +1.Var(id=2) = 0
             NOT
                Var(id=3)
             -1.Var(id=4) = 0
                      |
                      |
                      V

      or
         Var(id=3)
         NOT
            -1.Var(id=4) +1.Var(id=2) = 0
         NOT
            Var(id=3)
         -1.Var(id=4) = 0
    '''

    formula = dsl._exists(
        ( Var(id=1), ),
        dsl._and(
            dsl._eq([ (-1, Var(2)), (1, Var(1)) ], 1),
            dsl._or(
                Var(3),
                dsl._eq([ (-1, Var(4)), (1, Var(2)) ], 1),
                dsl._neg( Var(3) ),
                dsl._eq([ (-1, Var(4)) ], 0),
            )
        )
    )

    var_use_info = Variable_Use_Info()
    scan_variable_use(formula, var_use_info)

    assert len(var_use_info.relation_uses[Var(1)]) == 1
    assert len(var_use_info.relation_uses[Var(2)]) == 2

    result = remove_atoms_satisfied_by_unconstrained_vars(formula, var_use_info, desired_polarity=True)

    expected_result = dsl._or(
        Var(3),
        dsl._eq([ (-1, Var(4)), (1, Var(2)) ], 1),
        dsl._neg( Var(3) ),
        dsl._eq([ (-1, Var(4)) ], 0),
    )

    pprint_formula(result)

    assert result == expected_result


def test_remove_atoms_satisfied_by_unconstrained_vars_requires_unit_gcd_for_equations():
    """
    Regression for the TODO.md-documented unsoundness: dropping an equation to `BoolLiteral(True)`
    just because some variable in it is used nowhere else is only valid if that variable (or,
    jointly, every such unconstrained variable in the equation) can reach *every* residue - i.e.
    their combined gcd is 1. A variable with a non-unit coefficient can only ever contribute a
    multiple of that coefficient, so the equation still constrains the *other* variables even
    though the unconstrained one looks "free".

    `(and (= (+ (* 3 x) z) 3) (<= z 0))` (the exact counter-example from TODO.md: satisfied by
    z=-1, x irrelevant to the <=, but no integer x solves 3x - 1 = 3) must NOT collapse to True.
    """
    x, z = Var(1), Var(2)
    formula = dsl._and(
        dsl._eq([(3, x), (1, z)], 3),
        Relation(vars=[z], coefs=[1], rhs=0, predicate_symbol='<='),
    )

    var_use_info = Variable_Use_Info()
    scan_variable_use(formula, var_use_info)

    result = remove_atoms_satisfied_by_unconstrained_vars(formula, var_use_info, desired_polarity=True)

    assert result == formula


def test_remove_atoms_satisfied_by_unconstrained_vars_drops_equations_solvable_for_any_residue():
    """
    The flip side of the regression above: an equation *should* still be dropped when its
    unconstrained variable(s) really can reach any residue - a lone unconstrained variable with
    coefficient +-1, or several unconstrained variables whose coefficients' combined gcd is 1.
    """
    unit_coef_var = Var(1)
    unit_coef_formula = Relation(vars=[unit_coef_var], coefs=[1], rhs=3, predicate_symbol='=')
    var_use_info = Variable_Use_Info()
    scan_variable_use(unit_coef_formula, var_use_info)
    assert remove_atoms_satisfied_by_unconstrained_vars(unit_coef_formula, var_use_info, desired_polarity=True) == BoolLiteral(True)

    a, b = Var(1), Var(2)
    joint_gcd_one_formula = Relation(vars=[a, b], coefs=[2, 3], rhs=7, predicate_symbol='=')
    var_use_info = Variable_Use_Info()
    scan_variable_use(joint_gcd_one_formula, var_use_info)
    assert remove_atoms_satisfied_by_unconstrained_vars(joint_gcd_one_formula, var_use_info, desired_polarity=True) == BoolLiteral(True)


def test_alias_substitution_replaces_equals_by_equals():
    '''
    and                              and
       x - y = 0                        x - y = 0
       2y + x + z = 3      ---->        3x + z = 3     (y is known to equal x, substituted away)
    '''
    x, y, z = Var(1), Var(2), Var(3)

    eq_alias = dsl._eq([(1, x), (-1, y)], 0)                 # x - y = 0  =>  x = y
    atom = dsl._eq([(1, x), (2, y), (1, z)], 3)               # 2y + x + z = 3

    formula = dsl._and(eq_alias, atom)

    assertions = Asserted_Model_Properties()
    result = simplify_formula_using_model_properties(formula, assertions)

    expected_atom = Relation(vars=[x, z], coefs=[3, 1], rhs=3, predicate_symbol='=')
    expected_result = dsl._and(eq_alias, expected_atom)

    assert result == expected_result


def test_alias_substitution_applies_to_inequalities_too():
    '''
    and                              and
       x - y = 0                        x - y = 0
       x + 2y <= 9         ---->        3x <= 9
    '''
    x, y = Var(1), Var(2)

    eq_alias = dsl._eq([(1, x), (-1, y)], 0)
    inequality = Relation(vars=[x, y], coefs=[1, 2], rhs=9, predicate_symbol='<=')

    formula = dsl._and(eq_alias, inequality)

    assertions = Asserted_Model_Properties()
    result = simplify_formula_using_model_properties(formula, assertions)

    expected_inequality = Relation(vars=[x], coefs=[3], rhs=9, predicate_symbol='<=')
    expected_result = dsl._and(eq_alias, expected_inequality)

    assert result == expected_result


def test_alias_substitution_collapses_atom_that_becomes_a_tautology():
    '''
    and                              and
       x - y = 0                        x - y = 0
       2x - 2y = 0         ---->        TRUE           (already implied once y is substituted by x)
    '''
    x, y = Var(1), Var(2)

    eq_alias = dsl._eq([(1, x), (-1, y)], 0)
    redundant_atom = Relation(vars=[x, y], coefs=[2, -2], rhs=0, predicate_symbol='=')

    formula = dsl._and(eq_alias, redundant_atom)

    assertions = Asserted_Model_Properties()
    result = simplify_formula_using_model_properties(formula, assertions)

    # The AND's idempotent-children cleanup drops the resulting TRUE, leaving just the alias equation.
    assert result == eq_alias


def test_alias_substitution_does_not_leak_across_or_branches():
    '''
    or                                or
       and                               and
          x - y = 0                         x - y = 0
          2y + x + z = 3                    3x + z = 3
       2y + x + z = 3      ---->         2y + x + z = 3   (unchanged - the alias from the other branch
                                                             must not leak into this sibling branch)
    '''
    x, y, z = Var(1), Var(2), Var(3)

    eq_alias = dsl._eq([(1, x), (-1, y)], 0)
    atom = dsl._eq([(1, x), (2, y), (1, z)], 3)

    formula = dsl._or(
        dsl._and(eq_alias, atom),
        atom,
    )

    assertions = Asserted_Model_Properties()
    result = simplify_formula_using_model_properties(formula, assertions)

    expected_substituted_atom = Relation(vars=[x, z], coefs=[3, 1], rhs=3, predicate_symbol='=')
    expected_result = dsl._or(
        dsl._and(eq_alias, expected_substituted_atom),
        atom,
    )

    assert result == expected_result


def test_simplification_fragment_with_negated_shared_vars():
    '''
    Fragment reproducing a real formula shape: two equations over disjoint-looking variable pairs
    (Var(23)-Var(47) and Var(24)-Var(48)) both sit negated as siblings of one OR, nested inside
    NOT/AND/OR/exists layers that never establish a "similar equation" match for either of them -
    which is exactly the condition under which _register_unresolved_equation tries to turn a negated
    equation into an alias.

    not
       exists (Var(id=48))
          and
             -1.Var(id=47) +1.Var(id=48) = 0
             exists (Var(id=44))
                and
                   -1.Var(id=43) +1.Var(id=44) = 0
                   exists (Var(id=39))
                      and
                         -1.Var(id=38) +1.Var(id=39) = 0
                         or
                            NOT
                               +1.Var(id=15) -1.Var(id=16) = 0
                            and
                               Var(id=34)
                               or
                                  NOT
                                     +1.Var(id=23) -1.Var(id=47) = 0
                                  NOT
                                     +1.Var(id=24) -1.Var(id=48) = 0
    '''
    eq_47_48 = dsl._eq([(-1, Var(47)), (1, Var(48))], 0)
    eq_43_44 = dsl._eq([(-1, Var(43)), (1, Var(44))], 0)
    eq_38_39 = dsl._eq([(-1, Var(38)), (1, Var(39))], 0)
    eq_15_16 = dsl._eq([(1, Var(15)), (-1, Var(16))], 0)
    eq_23_47 = dsl._eq([(1, Var(23)), (-1, Var(47))], 0)
    eq_24_48 = dsl._eq([(1, Var(24)), (-1, Var(48))], 0)

    formula = dsl._neg(
        dsl._exists(
            (Var(48),),
            dsl._and(
                eq_47_48,
                dsl._exists(
                    (Var(44),),
                    dsl._and(
                        eq_43_44,
                        dsl._exists(
                            (Var(39),),
                            dsl._and(
                                eq_38_39,
                                dsl._or(
                                    dsl._neg(eq_15_16),
                                    dsl._and(
                                        Var(34),
                                        dsl._or(
                                            dsl._neg(eq_23_47),
                                            dsl._neg(eq_24_48),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    assertions = Asserted_Model_Properties()
    result = simplify_formula_using_model_properties(formula, assertions)
    pprint_formula(result)

    # V48, V44, V39 are each fully aliased away (V48=V47, V44=V43, V39=V38) and their now-unused
    # binders dropped - the substitution correctly reaches eq_24_48, which turns into an equation
    # over V47 (not V48). None of eq_15_16, eq_23_47 or the substituted eq_24_47 get turned into
    # aliases themselves: each sits under a NOT relative to the AND/OR branch it was found in, so
    # `_register_unresolved_equation` must leave them as plain (negated) relations.
    eq_24_47 = dsl._eq([(1, Var(24)), (-1, Var(47))], 0)
    expected_result = dsl._neg(
        dsl._or(
            dsl._neg(eq_15_16),
            dsl._and(
                Var(34),
                dsl._or(
                    dsl._neg(eq_23_47),
                    dsl._neg(eq_24_47),
                ),
            ),
        ),
    )

    assert result == expected_result


def test_asserted_bool_atom_values_are_read_back_faithfully():
    """
    Regression: `get_asserted_values_for_bool_atom` used to be written as
    `if atom_value := level.get(atom) is not None`, which binds the result of the *comparison* - so
    every recorded atom, including one asserted False, read back as True.
    """
    assertions = Asserted_Model_Properties()
    asserted_true, asserted_false, never_asserted = Var(id=1), Var(id=2), Var(id=3)

    assertions.assert_bool_atom(asserted_true, True)
    assertions.assert_bool_atom(asserted_false, False)

    assert assertions.get_asserted_values_for_bool_atom(asserted_true) is True
    assert assertions.get_asserted_values_for_bool_atom(asserted_false) is False
    assert assertions.get_asserted_values_for_bool_atom(never_asserted) is None


def test_asserted_bool_atom_values_are_scoped_innermost_first():
    assertions = Asserted_Model_Properties()
    atom = Var(id=1)

    assertions.assert_bool_atom(atom, False)
    assertions.insert_stack()
    assertions.assert_bool_atom(atom, True)

    assert assertions.get_asserted_values_for_bool_atom(atom) is True

    assertions.pop_stack()
    assert assertions.get_asserted_values_for_bool_atom(atom) is False


def test_congruence_is_unsat_gcd_check():
    """
    `4194304*x = 1048576 (mod 2**32)` has no solution: every value the left-hand side can take is a
    multiple of gcd(4194304, 2**32) = 4194304, but 1048576 is not - regression for the real
    formula (jain_7_..._i_11.smt2, see PROGRESS.md) where a wide substituted congruence like this
    slipped past preprocessing and blew up automaton construction instead of being recognised as
    unsatisfiable up front.
    """
    unsat_congruence = Congruence(vars=[Var(1)], coefs=[4194304], rhs=1048576, modulus=2**32)
    assert unsat_congruence.is_unsat()

    sat_congruence = Congruence(vars=[Var(1)], coefs=[1], rhs=1048576, modulus=2**32)
    assert not sat_congruence.is_unsat()

    # No variables at all - solvability collapses to a plain rhs % modulus check.
    assert Congruence(vars=[], coefs=[], rhs=1, modulus=4).is_unsat()
    assert not Congruence(vars=[], coefs=[], rhs=4, modulus=4).is_unsat()


def test_simplify_formula_using_model_properties_detects_unsat_congruence_after_substitution():
    """
    Regression for the same case as `test_congruence_is_unsat_gcd_check`, exercised through the
    actual pass: substituting a known alias into a congruence can turn a satisfiable congruence
    into an unsatisfiable one (e.g. `x` aliased to `4194304*y` turns `1*x = 1048576 (mod 2**32)`,
    trivially satisfiable, into the unsatisfiable congruence above) - this must be caught right
    after the substitution, not left for the backend to discover by exhausting memory on an
    automaton for an atom that can never hold.
    """
    x, y = Var(1), Var(2)
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            Relation(vars=[x, y], coefs=[1, -4194304], rhs=0, predicate_symbol='='),
            Congruence(vars=[x], coefs=[1], rhs=1048576, modulus=2**32),
        ),
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    assert simplified_formula == BoolLiteral(False)


def test_simplify_formula_using_model_properties_detects_unsat_equation_after_substitution():
    """
    The equation counterpart of the congruence case above: substituting the alias `x = 3` into
    `2x + 3z = 7` leaves `3z = 1`, which no integer `z` satisfies. Before the check, the equation was
    kept and reached `build_nfa_from_linear_equality`, which raised StopIteration on the automaton's
    empty set of final states.
    """
    x, z = Var(1), Var(2)
    formula = AST_Connective(
        referenced_vars=(x, z),
        type=Connective_Type.AND,
        children=(
            Relation(vars=[x], coefs=[1], rhs=3, predicate_symbol='='),
            Relation(vars=[x, z], coefs=[2, 3], rhs=7, predicate_symbol='='),
        ),
    )

    assertions = Asserted_Model_Properties()
    simplified_formula = simplify_formula_using_model_properties(formula, assertions)

    assert simplified_formula == BoolLiteral(False)


def _less_or_equal(var_coef_pairs: list[tuple[int, Var]], rhs: int) -> Relation:
    var_coef_pairs = sorted(var_coef_pairs, key=lambda var_coef_pair: var_coef_pair[1])
    coefs, vars = zip(*var_coef_pairs)
    return Relation(vars=list(vars), coefs=list(coefs), rhs=rhs, predicate_symbol='<=')


def test_remove_atoms_satisfied_by_unconstrained_vars_falsifies_negative_atom_with_existential_binder():
    """
    `(not (and (<= x s) (<= y 0) (<= (- y) 0)))` with `x`, `s`, `y` free: `x <= s` is under one
    negation and `x` is (implicitly) existential, so the witness for `x` makes the atom False. The
    conjunction becomes False and the formula becomes True (e.g., x = s + 1 satisfies it for any y).
    """
    x, s, y = Var(1), Var(2), Var(3)
    atom_with_unconstrained_var = _less_or_equal([(1, x), (-1, s)], 0)
    formula = dsl._neg(dsl._and(
        atom_with_unconstrained_var,
        _less_or_equal([(1, y)], 0),
        _less_or_equal([(-1, y)], 0),
    ))

    var_use_info = Variable_Use_Info()
    scan_variable_use(formula, var_use_info)

    assert remove_atoms_satisfied_by_unconstrained_vars(atom_with_unconstrained_var, var_use_info,
                                                        desired_polarity=False) == BoolLiteral(False)
    assert remove_atoms_satisfied_by_unconstrained_vars(formula, var_use_info, desired_polarity=True) == BoolLiteral(True)


def test_remove_atoms_satisfied_by_unconstrained_vars_falsifies_positive_atom_with_universal_binder():
    """
    `(not (exists ((x Int)) (not (and (<= x s) (<= y 0) (<= (- y) 0)))))` with `s`, `y` free is
    `forall x. (x <= s and y = 0)`, which is unsatisfiable. `x` is bound by an existential quantifier
    under one negation (binder polarity False) and `x <= s` has polarity True, so the witness for
    `x` makes the atom False. The formula becomes False.
    """
    x, s, y = Var(1), Var(2), Var(3)
    formula = dsl._neg(dsl._exists((x,), dsl._neg(dsl._and(
        _less_or_equal([(1, x), (-1, s)], 0),
        _less_or_equal([(1, y)], 0),
        _less_or_equal([(-1, y)], 0),
    ))))

    var_use_info = Variable_Use_Info()
    scan_variable_use(formula, var_use_info)

    assert remove_atoms_satisfied_by_unconstrained_vars(formula, var_use_info, desired_polarity=True) == BoolLiteral(False)


def test_remove_atoms_satisfied_by_unconstrained_vars_keeps_atom_whose_other_var_is_in_later_alternation_block():
    """
    `(exists ((y Int)) (not (exists ((x Int)) (and (<= (+ y x) 0) (<= x 0)))))` is
    `exists y. forall x. not (y + x <= 0 and x <= 0)`, which is unsatisfiable (x = min(0, -y)).
    `y` is used only once, but `x` is bound in a later alternation block (block 1) than `y`
    (block 0), so `y` cannot be chosen after `x` and must not decide `y + x <= 0`. `x` is used twice.
    The formula is left unchanged.
    """
    y, x = Var(1), Var(2)
    formula = dsl._exists((y,), dsl._neg(dsl._exists((x,), dsl._and(
        _less_or_equal([(1, y), (1, x)], 0),
        _less_or_equal([(1, x)], 0),
    ))))

    var_use_info = Variable_Use_Info()
    scan_variable_use(formula, var_use_info)

    assert remove_atoms_satisfied_by_unconstrained_vars(formula, var_use_info, desired_polarity=True) == formula


def test_alias_from_equation_listed_after_its_siblings_is_substituted_into_them():
    '''
    The equation defining v is the last child of the conjunction. Model reasoning visits equations
    before their siblings, so the siblings are rewritten using v = 5c + r and the binder of v is dropped,
    independently of the input order of the children.

    not                                     not
       exists (c, r)                           exists (c, r)
          and                                     and
             -r <= -1                                -r <= -1
             r <= 4                                  r <= 4
             exists (v)              ---->           and
                and                                     5c + r <= -1
                   v <= -1                              -x + 5c + r <= 0
                   -x + v <= 0
                   v - 5c - r = 0
    '''
    x, c, r, v = Var(1), Var(2), Var(3), Var(4)

    lower_bound_on_r = Relation(vars=[r], coefs=[-1], rhs=-1, predicate_symbol='<=')
    upper_bound_on_r = Relation(vars=[r], coefs=[1], rhs=4, predicate_symbol='<=')

    formula = dsl._neg(dsl._exists((c, r), dsl._and(
        lower_bound_on_r,
        upper_bound_on_r,
        dsl._exists((v,), dsl._and(
            Relation(vars=[v], coefs=[1], rhs=-1, predicate_symbol='<='),
            Relation(vars=[x, v], coefs=[-1, 1], rhs=0, predicate_symbol='<='),
            dsl._eq([(1, v), (-5, c), (-1, r)], 0),
        )),
    )))

    result = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    expected_result = dsl._neg(dsl._exists((c, r), dsl._and(
        lower_bound_on_r,
        upper_bound_on_r,
        dsl._and(
            Relation(vars=[c, r], coefs=[5, 1], rhs=-1, predicate_symbol='<='),
            Relation(vars=[x, c, r], coefs=[-1, 5, 1], rhs=0, predicate_symbol='<='),
        ),
    )))

    assert result == expected_result


def _contains_congruence(node) -> bool:
    match node:
        case Congruence():
            return True
        case AST_Connective():
            return any(_contains_congruence(child) for child in node.children)
        case AST_Negation():
            return _contains_congruence(node.child)
        case _:
            return hasattr(node, 'child') and _contains_congruence(node.child)


def _congruence_whose_period_the_bounds_of_x_cover(x: Var, *, quantify_x: bool):
    ''' (0 <= x <= 1  and  x = 0 (mod 2)), optionally under `exists x`; the congruence fixes x = 0. '''
    conjunction = dsl._and(
        Relation(vars=[x], coefs=[-1], rhs=0, predicate_symbol='<='),
        Relation(vars=[x], coefs=[1], rhs=1, predicate_symbol='<='),
        Congruence(vars=[x], coefs=[1], rhs=0, modulus=2),
    )
    return dsl._exists((x,), conjunction) if quantify_x else conjunction


def test_congruence_over_free_var_covered_by_its_bounds_is_dropped_for_a_whole_formula():
    # Over a whole formula, `x` occurring nowhere else makes it free to pick, so the congruence can go.
    formula = _congruence_whose_period_the_bounds_of_x_cover(Var(1), quantify_x=False)

    result = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert not _contains_congruence(result)


def test_congruence_over_free_var_is_kept_when_free_vars_may_be_constrained_outside():
    # A DPLL(T) assertion: `phi` may require x = 1, which the congruence excludes.
    formula = _congruence_whose_period_the_bounds_of_x_cover(Var(1), quantify_x=False)

    assertions = Asserted_Model_Properties(free_vars_may_be_constrained_outside_the_formula=True)
    result = simplify_formula_using_model_properties(formula, assertions)

    assert _contains_congruence(result)


def test_congruence_over_quantified_var_is_dropped_when_free_vars_may_be_constrained_outside():
    formula = _congruence_whose_period_the_bounds_of_x_cover(Var(1), quantify_x=True)

    assertions = Asserted_Model_Properties(free_vars_may_be_constrained_outside_the_formula=True)
    result = simplify_formula_using_model_properties(formula, assertions)

    assert not _contains_congruence(result)


def test_hard_bound_implied_by_enclosing_conjunction_is_replaced_by_true():
    # (and (-x <= -5) (<= y 3) (or (= y 1) (-x <= -3)))  ---->  (and (-x <= -5) (<= y 3))
    x, y = Var(1), Var(2)
    lower_bound_on_x = Relation(vars=[x], coefs=[-1], rhs=-5, predicate_symbol='<=')
    upper_bound_on_y = Relation(vars=[y], coefs=[1], rhs=3, predicate_symbol='<=')
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            lower_bound_on_x,
            upper_bound_on_y,
            AST_Connective(
                referenced_vars=(x, y),
                type=Connective_Type.OR,
                children=(
                    Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='='),
                    Relation(vars=[x], coefs=[-1], rhs=-3, predicate_symbol='<='),
                ),
            ),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(
        AST_Connective(referenced_vars=(x, y), type=Connective_Type.AND, children=(lower_bound_on_x, upper_bound_on_y)))


def test_hard_bound_contradicted_by_enclosing_conjunction_is_replaced_by_false():
    # (and (-x <= -5) (or (= y 1) (<= x 4)))  ---->  (and (-x <= -5) (= y 1))
    x, y = Var(1), Var(2)
    lower_bound_on_x = Relation(vars=[x], coefs=[-1], rhs=-5, predicate_symbol='<=')
    y_equals_one = Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='=')
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            lower_bound_on_x,
            AST_Connective(
                referenced_vars=(x, y),
                type=Connective_Type.OR,
                children=(y_equals_one, Relation(vars=[x], coefs=[1], rhs=4, predicate_symbol='<=')),
            ),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(
        AST_Connective(referenced_vars=(x, y), type=Connective_Type.AND, children=(lower_bound_on_x, y_equals_one)))


def test_hard_bound_in_one_disjunct_does_not_affect_sibling_disjunct():
    # (or (-x <= -5) (-x <= -3)) must stay unchanged: the first disjunct does not hold in the second.
    x = Var(1)
    formula = AST_Connective(
        referenced_vars=(x,),
        type=Connective_Type.OR,
        children=(
            Relation(vars=[x], coefs=[-1], rhs=-5, predicate_symbol='<='),
            Relation(vars=[x], coefs=[-1], rhs=-3, predicate_symbol='<='),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(formula)


def _make_floor_division_definition(dividend: Var, quotient: Var, divisor: int) -> tuple[Relation, Relation]:
    """ `0 <= dividend - divisor*quotient <= divisor - 1`, i.e., quotient = floor(dividend / divisor). """
    return (
        Relation(vars=[dividend, quotient], coefs=[-1, divisor], rhs=0, predicate_symbol='<='),
        Relation(vars=[dividend, quotient], coefs=[1, -divisor], rhs=divisor - 1, predicate_symbol='<='),
    )


def test_bound_derived_through_division_definition_decides_nested_bound():
    # x >= 135 AND q = floor(x/5) implies q >= 27, so (or (q <= -1) (= y 1)) becomes (= y 1).
    x, q, y = Var(1), Var(2), Var(3)
    lower_bound_on_x = Relation(vars=[x], coefs=[-1], rhs=-135, predicate_symbol='<=')
    division_lower, division_upper = _make_floor_division_definition(x, q, 5)
    y_equals_one = Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='=')
    formula = AST_Connective(
        referenced_vars=(x, q, y),
        type=Connective_Type.AND,
        children=(
            lower_bound_on_x,
            division_lower,
            division_upper,
            AST_Connective(
                referenced_vars=(q, y),
                type=Connective_Type.OR,
                children=(Relation(vars=[q], coefs=[1], rhs=-1, predicate_symbol='<='), y_equals_one),
            ),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    expected_formula = AST_Connective(
        referenced_vars=(x, q, y),
        type=Connective_Type.AND,
        children=(lower_bound_on_x, division_lower, division_upper, y_equals_one),
    )
    assert format_formula(simplified_formula) == format_formula(expected_formula)


def test_derived_bound_does_not_remove_its_own_premise():
    # x >= 135 AND q = floor(x/5) gives q >= 27, which gives back x >= 135. The atom x >= 135 is the
    # premise of that derivation and must be kept.
    x, q = Var(1), Var(2)
    lower_bound_on_x = Relation(vars=[x], coefs=[-1], rhs=-135, predicate_symbol='<=')
    division_lower, division_upper = _make_floor_division_definition(x, q, 5)
    formula = AST_Connective(
        referenced_vars=(x, q),
        type=Connective_Type.AND,
        children=(lower_bound_on_x, division_lower, division_upper),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(formula)


def test_bound_derivation_terminates_on_system_without_fixpoint():
    # x <= y - 1 AND y <= x AND x >= 0 raises the lower bounds of x and y in every round. It is unsatisfiable;
    # the derivation must stop and must not produce a wrong verdict.
    x, y = Var(1), Var(2)
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            Relation(vars=[x, y], coefs=[1, -1], rhs=-1, predicate_symbol='<='),
            Relation(vars=[x, y], coefs=[-1, 1], rhs=0, predicate_symbol='<='),
            Relation(vars=[x], coefs=[-1], rhs=0, predicate_symbol='<='),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert simplified_formula == BoolLiteral(False) or format_formula(simplified_formula) == format_formula(formula)


def test_bound_derived_in_one_disjunct_does_not_affect_sibling_disjunct():
    # (or (and (x >= 135) q = floor(x/5)) (q <= -1)): q >= 27 holds only in the first disjunct.
    x, q = Var(1), Var(2)
    division_lower, division_upper = _make_floor_division_definition(x, q, 5)
    formula = AST_Connective(
        referenced_vars=(x, q),
        type=Connective_Type.OR,
        children=(
            AST_Connective(
                referenced_vars=(x, q),
                type=Connective_Type.AND,
                children=(Relation(vars=[x], coefs=[-1], rhs=-135, predicate_symbol='<='), division_lower, division_upper),
            ),
            Relation(vars=[q], coefs=[1], rhs=-1, predicate_symbol='<='),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(formula)


def test_conjunction_with_empty_derived_interval_is_false():
    # x >= 10 AND x <= 20 AND x + y <= 5 AND y >= 0: x + y >= 10 > 5.
    x, y = Var(1), Var(2)
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            Relation(vars=[x], coefs=[-1], rhs=-10, predicate_symbol='<='),
            Relation(vars=[x], coefs=[1], rhs=20, predicate_symbol='<='),
            Relation(vars=[x, y], coefs=[1, 1], rhs=5, predicate_symbol='<='),
            Relation(vars=[y], coefs=[-1], rhs=0, predicate_symbol='<='),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert simplified_formula == BoolLiteral(False)


def _run_unconstrained_vars_pass(formula):
    var_uses = Variable_Use_Info()
    scan_variable_use(formula, var_uses)
    # The free variables of `formula` stand for variables that are also used outside of it: an equation
    # over them is scanned (but not added to `formula`), so that the pass treats only the quantified
    # variables as unconstrained.
    free_vars = sorted(formula.referenced_vars, key=lambda var: var.id)
    scan_variable_use(Relation(vars=free_vars, coefs=[1] * len(free_vars), rhs=0, predicate_symbol='='), var_uses)
    return remove_atoms_satisfied_by_unconstrained_vars(formula, var_uses, desired_polarity=True)


def _make_lower_and_upper_bound(var: Var, lower: int, upper: int) -> tuple[Relation, Relation]:
    return (Relation(vars=[var], coefs=[-1], rhs=-lower, predicate_symbol='<='),
            Relation(vars=[var], coefs=[1], rhs=upper, predicate_symbol='<='))


def test_quantified_var_used_only_in_satisfiable_bounds_is_dropped():
    # exists v. (and (0 <= v) (v <= 4) (x + y <= 3))  ---->  x + y <= 3
    from amaya.relations_structures import AST_Quantifier
    v, x, y = Var(1), Var(2), Var(3)
    remaining_atom = Relation(vars=[x, y], coefs=[1, 1], rhs=3, predicate_symbol='<=')
    formula = AST_Quantifier(
        referenced_vars=(x, y), bound_vars=(v,),
        child=AST_Connective(referenced_vars=(v, x, y), type=Connective_Type.AND,
                             children=(*_make_lower_and_upper_bound(v, 0, 4), remaining_atom)),
    )

    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(remaining_atom)


def test_quantified_var_with_unsatisfiable_bounds_is_kept():
    from amaya.relations_structures import AST_Quantifier
    v, x, y = Var(1), Var(2), Var(3)
    formula = AST_Quantifier(
        referenced_vars=(x, y), bound_vars=(v,),
        child=AST_Connective(referenced_vars=(v, x, y), type=Connective_Type.AND,
                             children=(*_make_lower_and_upper_bound(v, 5, 4),
                                       Relation(vars=[x, y], coefs=[1, 1], rhs=3, predicate_symbol='<='))),
    )

    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(formula)


def test_free_var_used_only_in_bounds_is_kept():
    x, y = Var(1), Var(2)
    formula = AST_Connective(referenced_vars=(x, y), type=Connective_Type.AND,
                             children=(*_make_lower_and_upper_bound(x, 0, 4),
                                       Relation(vars=[x, y], coefs=[1, 1], rhs=3, predicate_symbol='<='),
                                       Relation(vars=[y], coefs=[-1], rhs=0, predicate_symbol='<=')))
    # x is free, and it also occurs in a two-variable relation.
    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(formula)


def test_quantified_var_used_only_in_bounds_under_negated_quantifier_is_dropped():
    # not (exists v. (and (0 <= v) (v <= 4) (x <= 3)))  ---->  not (x <= 3)
    # The AND occurs positively in the body of v's quantifier, so the witness for v makes the bounds True.
    from amaya.relations_structures import AST_Quantifier
    v, x = Var(1), Var(2)
    x_upper_bound = Relation(vars=[x], coefs=[1], rhs=3, predicate_symbol='<=')
    formula = AST_Negation(referenced_vars=(x,), child=AST_Quantifier(
        referenced_vars=(x,), bound_vars=(v,),
        child=AST_Connective(referenced_vars=(v, x), type=Connective_Type.AND,
                             children=(*_make_lower_and_upper_bound(v, 0, 4), x_upper_bound)),
    ))

    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(AST_Negation(referenced_vars=(x,), child=x_upper_bound))


def test_quantified_var_used_only_in_bounds_of_negated_conjunction_is_kept():
    # exists v. not (and (0 <= v) (v <= 4) (x <= 3)) is True (pick v = 5); the AND occurs negatively in the
    # body of v's quantifier, so the bounds must not be replaced by True (that would give not (x <= 3)).
    from amaya.relations_structures import AST_Quantifier
    v, x = Var(1), Var(2)
    formula = AST_Quantifier(
        referenced_vars=(x,), bound_vars=(v,),
        child=AST_Negation(referenced_vars=(v, x), child=AST_Connective(
            referenced_vars=(v, x), type=Connective_Type.AND,
            children=(*_make_lower_and_upper_bound(v, 0, 4), Relation(vars=[x], coefs=[1], rhs=3, predicate_symbol='<='))),
        ),
    )

    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(formula)


def test_quantified_var_bounds_split_across_disjuncts_are_kept():
    # exists v. (or (and (0 <= v) (x <= 3)) (and (v <= 4) (y <= 3))): v occurs in two different ANDs.
    from amaya.relations_structures import AST_Quantifier
    v, x, y = Var(1), Var(2), Var(3)
    lower_bound_on_v, upper_bound_on_v = _make_lower_and_upper_bound(v, 0, 4)
    formula = AST_Quantifier(
        referenced_vars=(x, y), bound_vars=(v,),
        child=AST_Connective(referenced_vars=(v, x, y), type=Connective_Type.OR, children=(
            AST_Connective(referenced_vars=(v, x), type=Connective_Type.AND,
                           children=(lower_bound_on_v, Relation(vars=[x], coefs=[1], rhs=3, predicate_symbol='<='))),
            AST_Connective(referenced_vars=(v, y), type=Connective_Type.AND,
                           children=(upper_bound_on_v, Relation(vars=[y], coefs=[1], rhs=3, predicate_symbol='<='))),
        )),
    )

    simplified_formula = _run_unconstrained_vars_pass(formula)

    assert format_formula(simplified_formula) == format_formula(formula)


def test_implied_bound_in_nested_conjunction_is_dropped():
    # (and (-x <= -5) (or (and (-x <= -3) (= y 1)) (= y 2)))  ---->  (and (-x <= -5) (or (= y 1) (= y 2)))
    x, y = Var(1), Var(2)
    outer_lower_bound = Relation(vars=[x], coefs=[-1], rhs=-5, predicate_symbol='<=')
    formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            outer_lower_bound,
            AST_Connective(referenced_vars=(x, y), type=Connective_Type.OR, children=(
                AST_Connective(referenced_vars=(x, y), type=Connective_Type.AND, children=(
                    Relation(vars=[x], coefs=[-1], rhs=-3, predicate_symbol='<='),
                    Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='='),
                )),
                Relation(vars=[y], coefs=[1], rhs=2, predicate_symbol='='),
            )),
        ),
    )
    expected_formula = AST_Connective(
        referenced_vars=(x, y),
        type=Connective_Type.AND,
        children=(
            outer_lower_bound,
            AST_Connective(referenced_vars=(x, y), type=Connective_Type.OR, children=(
                Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='='),
                Relation(vars=[y], coefs=[1], rhs=2, predicate_symbol='='),
            )),
        ),
    )

    simplified_formula = simplify_formula_using_model_properties(formula, Asserted_Model_Properties())

    assert format_formula(simplified_formula) == format_formula(expected_formula)
