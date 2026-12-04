from amaya.preprocessing.antiprenexing import miniscope_quantifiers
from amaya.relations_structures import (
    AST_Connective,
    AST_Quantifier,
    Congruence,
    Connective_Type,
    Relation,
    Var,
)


def _bounds(var: Var, lower: int, upper: int):
    return (Relation(vars=[var], coefs=[-1], rhs=-lower, predicate_symbol='<='),
            Relation(vars=[var], coefs=[1], rhs=upper, predicate_symbol='<='))


def test_tie_is_broken_by_quantifying_the_var_with_the_largest_range_outermost():
    # The block of verisec_sendmail__tTflag_arr_one_loop_false-unreach-call_true-termination.i_11 under
    # --opt-fixpoint. Vars 6, 8, 9 occur in 4 children each when the tie is reached; var 8 has the largest range.
    v4, v5, v6, v7, v8, v9, v10 = (Var(i) for i in range(4, 11))
    atoms = (
        *_bounds(v6, 48, 57),
        *_bounds(v8, 0, 2**31 - 1),
        *_bounds(v9, 48, 57),
        *_bounds(v10, -2**31, 2**32 - 1),
        Congruence(vars=[v4, v9], coefs=[1, 255], rhs=0, modulus=256),
        Congruence(vars=[v8, v9, v10], coefs=[10, 1, 2**32 - 1], rhs=48, modulus=2**32),
        Congruence(vars=[v5, v6], coefs=[1, 255], rhs=0, modulus=256),
        Congruence(vars=[v6, v7, v8], coefs=[1, 10, 2**32 - 1], rhs=48, modulus=2**32),
    )
    referenced_vars = (v4, v5, v6, v7, v8, v9, v10)
    block = AST_Quantifier(referenced_vars=referenced_vars, bound_vars=(v4, v5, v6, v8, v9, v10),
                           child=AST_Connective(referenced_vars=referenced_vars, type=Connective_Type.AND, children=atoms))

    result = miniscope_quantifiers(block)

    assert isinstance(result, AST_Quantifier)
    assert result.bound_vars == (v8,)
