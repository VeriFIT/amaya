from collections import defaultdict
import functools
import math

from typing import Dict, Iterable, List, Optional, Set
from amaya import logger
from amaya.relations_structures import (
    AST_Connective,
    AST_Negation,
    AST_Quantifier,
    ASTp_Leaf_Type_List,
    ASTp_Node,
    BoolLiteral,
    Congruence,
    Connective_Type,
    Relation,
    Var,
    pprint_formula
)


def get_referenced_vars(ast: ASTp_Node) -> Iterable[Var]:
    match ast:
        case Var():
            return (ast,)
        case Relation() | Congruence():
            return ast.vars
        case BoolLiteral():
            return tuple()
        case _:
            return ast.referenced_vars


LAZY_CONSTRUCTION_MAX_VARS = 24
""" Mirrors `amaya/parse.py:LAZY_EVALUATION_MAX_VARS`, the variable limit of `try_lazy_construct_conjunction`. """

MINISCOPE_GUARD_MIN_INEQUATION_ABSOLUTE_RHS = 1000
""" A lazily constructible block is kept flat only if some inequation has |rhs| at least this. """

MINISCOPE_GUARD_MODULUS_LIMIT = 2**16
""" A lazily constructible block is kept flat only if all its congruences have modulus below this. """


def _find_reason_to_miniscope_lazily_constructible_block(quantif_node: AST_Quantifier) -> Optional[str]:
    """
    Decide whether a quantifier over a conjunction of atoms should be miniscoped, assuming that the quantifier
    is not merged with others. The block is kept flat (None is returned) if all of the following hold:
      - the body is a conjunction of Relation/Congruence atoms over at most LAZY_CONSTRUCTION_MAX_VARS
        variables, so `parse.py:try_lazy_construct_conjunction` constructs it;
      - at least two bound variables occur in the atoms and they are connected through shared atoms,
        so miniscoping would nest quantifiers and the outer quantifier would not be lazily constructible;
      - there is no equation;
      - some inequation has |rhs| >= MINISCOPE_GUARD_MIN_INEQUATION_ABSOLUTE_RHS;
      - every congruence has modulus < MINISCOPE_GUARD_MODULUS_LIMIT.
    The lazy construction keeps only Pareto-optimal inequation constants in a macrostate
    (`mtbdd-backend/src/lazy.cpp:find_pareto_optimal_position`); the eager intersection, projection and
    determinization of the miniscoped form does not.

    :returns: The first violated condition (the block is to be miniscoped), or None (the block is kept flat).
    """
    connective = quantif_node.child
    if not (isinstance(connective, AST_Connective) and connective.type == Connective_Type.AND):
        return 'body is not a conjunction'

    atoms = connective.children
    if not all(isinstance(child, (Relation, Congruence)) for child in atoms):
        return 'conjunction contains a non-atom'

    conjunction_vars = set(var for atom in atoms for var in atom.vars)  # type: ignore
    if len(conjunction_vars) > LAZY_CONSTRUCTION_MAX_VARS:
        return f'conjunction has {len(conjunction_vars)} > {LAZY_CONSTRUCTION_MAX_VARS} variables'

    bound_vars_in_atoms = set(quantif_node.bound_vars).intersection(conjunction_vars)
    if len(bound_vars_in_atoms) < 2:
        return 'fewer than two bound variables occur in the atoms'

    # Union-find over the bound variables; two bound variables are connected if they share an atom.
    component_representative: Dict[Var, Var] = {var: var for var in bound_vars_in_atoms}

    def find_representative(var: Var) -> Var:
        while component_representative[var] != var:
            var = component_representative[var]
        return var

    for atom in atoms:
        atom_bound_vars = [var for var in atom.vars if var in bound_vars_in_atoms]  # type: ignore
        for var in atom_bound_vars[1:]:
            component_representative[find_representative(var)] = find_representative(atom_bound_vars[0])

    if len(set(find_representative(var) for var in bound_vars_in_atoms)) > 1:
        return 'bound variables are not connected through shared atoms'

    if any(isinstance(atom, Relation) and atom.predicate_symbol == '=' for atom in atoms):
        return 'conjunction contains an equation'

    if any(isinstance(atom, Congruence) and atom.modulus >= MINISCOPE_GUARD_MODULUS_LIMIT for atom in atoms):
        return f'conjunction contains a congruence with modulus >= {MINISCOPE_GUARD_MODULUS_LIMIT}'

    if not any(isinstance(atom, Relation) and abs(atom.rhs) >= MINISCOPE_GUARD_MIN_INEQUATION_ABSOLUTE_RHS for atom in atoms):
        return f'no inequation has |rhs| >= {MINISCOPE_GUARD_MIN_INEQUATION_ABSOLUTE_RHS}'

    return None


def _compute_value_range_sizes_from_hard_bounds(atoms: Iterable[ASTp_Node], vars: Iterable[Var]) -> Dict[Var, float]:
    """
    Compute, for every given variable, the number of integer values allowed by the single-variable
    inequations a*x <= c among the given atoms (other atoms are ignored).

    :returns: Mapping var -> number of values; math.inf if the variable lacks a lower or an upper bound.
    """
    lower_bounds: Dict[Var, int] = {}
    upper_bounds: Dict[Var, int] = {}
    vars = set(vars)
    for atom in atoms:
        if not (isinstance(atom, Relation) and atom.predicate_symbol == '<=' and len(atom.vars) == 1):
            continue
        var, coef = atom.vars[0], atom.coefs[0]
        if var not in vars or coef == 0:
            continue
        if coef > 0:
            upper_bound = atom.rhs // coef
            upper_bounds[var] = min(upper_bounds.get(var, upper_bound), upper_bound)
        else:
            lower_bound = -(atom.rhs // -coef)  # ceil(rhs / coef) for coef < 0
            lower_bounds[var] = max(lower_bounds.get(var, lower_bound), lower_bound)

    range_sizes: Dict[Var, float] = {}
    for var in vars:
        if var in lower_bounds and var in upper_bounds:
            range_sizes[var] = max(upper_bounds[var] - lower_bounds[var] + 1, 0)
        else:
            range_sizes[var] = math.inf
    return range_sizes


def _perform_miniscoping(quantif_node: AST_Quantifier) -> ASTp_Node:
    if isinstance(quantif_node.child, AST_Negation):
        return quantif_node

    if isinstance(quantif_node.child, AST_Connective) and quantif_node.child.type == Connective_Type.EQUIV:
        # @Incomplete: we would be passing a quantifier through a negation if we tried to push the quantifier
        #              inside, or?
        return quantif_node

    if isinstance(quantif_node.child, AST_Quantifier):
        bound_vars = sorted(set(quantif_node.bound_vars).union(quantif_node.child.bound_vars))
        merged_quantifier = AST_Quantifier(referenced_vars=quantif_node.referenced_vars, bound_vars=tuple(bound_vars), child=quantif_node.child.child)
        return _perform_miniscoping(merged_quantifier)

    if isinstance(quantif_node.child, ASTp_Leaf_Type_List):
        return quantif_node

    connective: AST_Connective = quantif_node.child

    if connective.type == Connective_Type.AND and all(isinstance(child, (Relation, Congruence)) for child in connective.children):
        reason_to_miniscope = _find_reason_to_miniscope_lazily_constructible_block(quantif_node)
        bound_var_ids = [var.id for var in quantif_node.bound_vars]
        if reason_to_miniscope is None:
            logger.info('Miniscoping guard: keeping the block of bound vars %s with %d atoms flat (lazily constructible, '
                        'inequations only with |rhs| >= %d).', bound_var_ids, len(connective.children),
                        MINISCOPE_GUARD_MIN_INEQUATION_ABSOLUTE_RHS)
            return quantif_node
        logger.info('Miniscoping guard: miniscoping the block of bound vars %s with %d atoms: %s.',
                    bound_var_ids, len(connective.children), reason_to_miniscope)

    bound_vars = set(quantif_node.bound_vars)

    scope_range = list(miniscope_quantifiers(child) for child in connective.children)

    # Ties in the number of children a bound variable occurs in are broken by preferring the variable with
    # fewer values allowed by its hard bounds, so that variables with large ranges are quantified outermost.
    value_range_sizes = _compute_value_range_sizes_from_hard_bounds(connective.children, bound_vars)

    min_var_covers_entire_scope = False
    while not min_var_covers_entire_scope and bound_vars:
        # Select var with min scope
        var_to_child_indices: Dict[Var, List[int]] = defaultdict(list)
        for child_idx, child in enumerate(scope_range):
            for var in get_referenced_vars(child):
                if var not in bound_vars:
                    continue
                var_to_child_indices[var].append(child_idx)

        if not var_to_child_indices:
            break

        min_scope_var = min(var_to_child_indices,
                            key=lambda var: (len(var_to_child_indices[var]), value_range_sizes[var], var))

        if len(var_to_child_indices[min_scope_var]) == len(scope_range):
            min_var_covers_entire_scope = True
            break

        # Make a new node capturing the min scope
        min_scope = tuple(scope_range[child_idx] for child_idx in var_to_child_indices[min_scope_var])
        _referenced_vars: Set[Var] = functools.reduce(set.union, tuple(get_referenced_vars(child) for child in min_scope), set())
        referenced_vars = tuple(sorted(_referenced_vars))

        if len(min_scope) > 1:
            miniscoped_subtree = AST_Connective(referenced_vars=referenced_vars,
                                                type=connective.type,
                                                children=min_scope,
                                                variable_bounds=connective.variable_bounds)
        else:
            miniscoped_subtree = min_scope[0]

        miniscoped_node = AST_Quantifier(referenced_vars=referenced_vars,
                                         bound_vars=(min_scope_var,),
                                         child=miniscoped_subtree)

        # Modify tree by removing the min_scope nodes that were put into one new node
        untouched_subtrees = [child for child_idx, child in enumerate(scope_range) if child_idx not in var_to_child_indices[min_scope_var]]
        scope_range = untouched_subtrees + [miniscoped_node]

        bound_vars.remove(min_scope_var)

    if len(scope_range) > 1:
        scope = AST_Connective(referenced_vars=quantif_node.referenced_vars, type=connective.type, children=tuple(scope_range))
        if not bound_vars:
            return scope
        result = AST_Quantifier(referenced_vars=quantif_node.referenced_vars, bound_vars=tuple(sorted(bound_vars)), child=scope)
        return result

    # Scope size is 1
    return scope_range[0]


def miniscope_quantifiers(ast: ASTp_Node):
    match ast:
        case Var() | Congruence() | Relation() | BoolLiteral():
            return ast
        case AST_Quantifier():
            result = _perform_miniscoping(ast)
            return result
        case AST_Connective():
            children = tuple(miniscope_quantifiers(child) for child in ast.children)
            return AST_Connective(referenced_vars=ast.referenced_vars, type=ast.type, children=children)
        case AST_Negation():
            child = miniscope_quantifiers(ast.child)
            return AST_Negation(referenced_vars=ast.referenced_vars, child=child)
        case _:
            raise NotImplementedError(f'Node {ast} is not handled when miniscoping quantifiers.')
