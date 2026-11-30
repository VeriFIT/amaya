from amaya.preprocessing.disjunctive_bounds import merge_hard_bounds_in_disjunctions
from amaya.relations_structures import (
    AST_Connective,
    AST_Negation,
    BoolLiteral,
    Connective_Type,
    Relation,
    Var,
    format_formula,
)

x, y = Var(1), Var(2)


def _lower_bound(var: Var, value: int) -> Relation:
    return Relation(vars=[var], coefs=[-1], rhs=-value, predicate_symbol='<=')


def _upper_bound(var: Var, value: int) -> Relation:
    return Relation(vars=[var], coefs=[1], rhs=value, predicate_symbol='<=')


def _or(*children):
    return AST_Connective(referenced_vars=(x, y), type=Connective_Type.OR, children=children)


def _and(*children):
    return AST_Connective(referenced_vars=(x, y), type=Connective_Type.AND, children=children)


def test_bounds_covering_all_integers_make_disjunction_true():
    # (or (x <= 300) (x >= 301) (y = 1))  ---->  True
    formula = _or(_upper_bound(x, 300), _lower_bound(x, 301), Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='='))
    assert merge_hard_bounds_in_disjunctions(formula) == BoolLiteral(True)


def test_bounds_leaving_a_gap_are_kept():
    # (or (x <= 300) (x >= 302)) excludes x = 301
    formula = _or(_upper_bound(x, 300), _lower_bound(x, 302))
    assert format_formula(merge_hard_bounds_in_disjunctions(formula)) == format_formula(formula)


def test_bounds_with_non_unit_coefficients_are_rounded():
    # 2x <= 5 is x <= 2, -3x <= -8 is x >= 3: together they cover all integers.
    formula = _or(Relation(vars=[x], coefs=[2], rhs=5, predicate_symbol='<='),
                  Relation(vars=[x], coefs=[-3], rhs=-8, predicate_symbol='<='))
    assert merge_hard_bounds_in_disjunctions(formula) == BoolLiteral(True)


def test_only_weakest_bound_in_each_direction_is_kept():
    # (or (x >= 5) (y <= 0) (x >= 3))  ---->  (or (y <= 0) (x >= 3))
    formula = _or(_lower_bound(x, 5), _upper_bound(y, 0), _lower_bound(x, 3))
    expected_formula = _or(_upper_bound(y, 0), _lower_bound(x, 3))
    assert format_formula(merge_hard_bounds_in_disjunctions(formula)) == format_formula(expected_formula)


def test_bounds_in_nested_conjunction_are_not_disjuncts():
    # (or (and (x <= 300) (y = 1)) (x >= 301)): x <= 300 is not a disjunct, nothing changes.
    formula = _or(_and(_upper_bound(x, 300), Relation(vars=[y], coefs=[1], rhs=1, predicate_symbol='=')),
                  _lower_bound(x, 301))
    assert format_formula(merge_hard_bounds_in_disjunctions(formula)) == format_formula(formula)


def test_disjunction_under_negation_is_rewritten():
    # (and (y <= 0) (not (or (x <= 0) (x >= 1))))  ---->  (and (y <= 0) False)
    formula = _and(_upper_bound(y, 0), AST_Negation(referenced_vars=(x,), child=_or(_upper_bound(x, 0), _lower_bound(x, 1))))
    expected_formula = _and(_upper_bound(y, 0), BoolLiteral(False))
    assert format_formula(merge_hard_bounds_in_disjunctions(formula)) == format_formula(expected_formula)
