import logging

from amaya.preprocessing.antiprenexing import miniscope_quantifiers
from amaya.relations_structures import (
    AST_Connective,
    AST_Quantifier,
    Congruence,
    Connective_Type,
    Relation,
    Var,
)


QUOTIENT, REMINDER, FREE_X = Var(1), Var(2), Var(3)


def _ineq(vars, coefs, rhs) -> Relation:
    return Relation(vars=list(vars), coefs=list(coefs), rhs=rhs, predicate_symbol='<=')


def _exists_conjunction(bound_vars, atoms) -> AST_Quantifier:
    referenced_vars = tuple(sorted(set(var for atom in atoms for var in atom.vars)))
    conjunction = AST_Connective(referenced_vars=referenced_vars, type=Connective_Type.AND, children=tuple(atoms))
    return AST_Quantifier(referenced_vars=referenced_vars, bound_vars=tuple(bound_vars), child=conjunction)


def _quotient_reminder_block(quotient_upper_bound: int, modulus: int = 5):
    """ exists QUOTIENT, REMINDER. QUOTIENT <= bound and 5*FREE_X - QUOTIENT <= -bound and 1 <= REMINDER <= 4
                                     and QUOTIENT + 4*REMINDER = 4 (mod modulus) """
    return _exists_conjunction(
        (QUOTIENT, REMINDER),
        [
            _ineq([QUOTIENT], [1], quotient_upper_bound),
            _ineq([FREE_X, QUOTIENT], [5, -1], -quotient_upper_bound),
            _ineq([REMINDER], [-1], -1),
            _ineq([REMINDER], [1], 4),
            Congruence(vars=[QUOTIENT, REMINDER], coefs=[1, 4], rhs=4, modulus=modulus),
        ])


def test_guard_keeps_lazily_constructible_block_with_large_inequation_constant_flat(caplog):
    block = _quotient_reminder_block(quotient_upper_bound=403018)
    with caplog.at_level(logging.INFO):
        result = miniscope_quantifiers(block)
    assert result == block
    assert 'Miniscoping guard: keeping the block' in caplog.text


def test_guard_miniscopes_block_with_small_inequation_constants(caplog):
    block = _quotient_reminder_block(quotient_upper_bound=10)
    with caplog.at_level(logging.INFO):
        result = miniscope_quantifiers(block)
    assert result != block
    assert 'no inequation has |rhs| >= 1000' in caplog.text


def test_guard_miniscopes_block_with_large_modulus(caplog):
    block = _quotient_reminder_block(quotient_upper_bound=403018, modulus=2**32)
    with caplog.at_level(logging.INFO):
        result = miniscope_quantifiers(block)
    assert result != block
    assert 'congruence with modulus' in caplog.text


def test_guard_miniscopes_block_with_equation(caplog):
    block = _exists_conjunction(
        (QUOTIENT, REMINDER),
        [
            _ineq([QUOTIENT], [-1], 0),
            _ineq([REMINDER], [-1], -403018),
            Relation(vars=[FREE_X, QUOTIENT, REMINDER], coefs=[-1, 337, 347], rhs=0, predicate_symbol='='),
        ])
    with caplog.at_level(logging.INFO):
        result = miniscope_quantifiers(block)
    assert result != block
    assert 'conjunction contains an equation' in caplog.text


def test_guard_miniscopes_block_with_unconnected_bound_vars(caplog):
    block = _exists_conjunction(
        (QUOTIENT, REMINDER),
        [
            _ineq([FREE_X, QUOTIENT], [1, -1], -403018),
            _ineq([FREE_X, REMINDER], [1, -1], -403018),
        ])
    with caplog.at_level(logging.INFO):
        result = miniscope_quantifiers(block)
    assert isinstance(result, AST_Connective)
    assert 'not connected through shared atoms' in caplog.text
