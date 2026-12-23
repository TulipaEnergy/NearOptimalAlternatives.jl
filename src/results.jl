"""
Structure holding the solutions for the near-optimal alternatives.

`tags` is optional per-solution metadata (e.g. the discovery direction and budget
level a point came from in a budget sweep). It is empty for the classic
single-budget generators and is only populated by [`generate_alternatives_sweep!`](@ref).
"""
mutable struct AlternativeSolutions
    solutions::Vector{Dict{VariableRef,Float64}}
    objective_values::Vector{Float64}
    tags::Vector{NamedTuple}
end

# Backward-compatible constructor: existing call sites build `AlternativeSolutions([], [])`
# and never touch `tags`, so default it to empty.
AlternativeSolutions(solutions, objective_values) =
    AlternativeSolutions(solutions, objective_values, NamedTuple[])

"""
    update_solutions!(results::AlternativeSolutions, model::JuMP.Model)

Update the set of results `AlternativeSolutions` with the variable values obtained when solving the JuMP model `model`.
"""
function update_solutions!(results::AlternativeSolutions, model::JuMP.Model)
    if !is_solved_and_feasible(model)
        throw(ErrorException("JuMP model $model not solved when trying to read results."))
    end

    # Retrieve all variable values from JuMP model.
    solution = Dict{VariableRef,Float64}()
    for v in all_variables(model)
        solution[v] = value(v)
    end
    push!(results.solutions, solution)

    # Retrieve the optimality gap constraint and store its value: the left-hand
    # side is the initial objective function, so this is the objective value of
    # the original problem evaluated at the new (alternative) solution.
    optimality_gap_constraint = constraint_by_name(model, "optimality_gap_constraint")
    if isnothing(optimality_gap_constraint)
        throw(
            ErrorException(
                "JuMP model $model has no constraint named `optimality_gap_constraint`",
            ),
        )
    end
    push!(results.objective_values, value(optimality_gap_constraint))
end

"""
    update_solutions!(results::AlternativeSolutions, model::JuMP.Model)

Update the set of results `AlternativeSolutions` with the variable values obtained when solving using Metaheuristics.

# Arguments
- `results::AlternativeSolutions`: set of solutions to add a new solution to.
- `state::Metaheuristics.State`: contains results to metaheuristic solve.
- `initial:solution::OrderedDict{VariableRef, Float64}`: used to identify the indices of the metaheuristic solution in the JuMP model.
- `fixed_variables::Dict{MOI.VariableIndex, Float64}`: set of fixed variables and their solution values.
- `model::JuMP.Model`: original model for which alternative solutions are found.
"""
function update_solutions!(
    results::AlternativeSolutions,
    state::Metaheuristics.State,
    initial_solution::OrderedDict{VariableRef,Float64},
    fixed_variables::Dict{MOI.VariableIndex,Float64},
    model::JuMP.Model,
)
    if !state.stop
        throw(
            ErrorException(
                "Metaheuristic state `state` not terminated when trying to read results.",
            ),
        )
    end

    best_solution = minimizer(state)
    solution = Dict{VariableRef,Float64}()
    index_map = Dict{Int64,Int64}()
    # Add all new results
    for (i, (k, _)) in enumerate(initial_solution)
        solution[k] = best_solution[i]
        index_map[k.index.value] = i
    end
    # Add values of fixed variables.
    for (k, v) in fixed_variables
        solution[JuMP.VariableRef(model, k)] = v
    end

    push!(results.solutions, solution)

    # Retrieve objective value to original problem.
    objective_value = extract_objective(
        JuMP.objective_function(model),
        best_solution,
        index_map,
        fixed_variables,
    )
    push!(results.objective_values, objective_value)
end


"""
    update_solutions!(results::AlternativeSolutions, model::JuMP.Model)

Update the set of results `AlternativeSolutions` with the variable values obtained when solving using PSOGA.

# Arguments
- `results::AlternativeSolutions`: set of solutions to add a new solution to.
- `state::Metaheuristics.State`: contains results to metaheuristic solve.
- `subBest::Vector{Any}`: contains the best results per subpopulation of PSOGA, which are the actual results of solving.
- `initial:solution::OrderedDict{VariableRef, Float64}`: used to identify the indices of the metaheuristic solution in the JuMP model.
- `fixed_variables::Dict{MOI.VariableIndex, Float64}`: set of fixed variables and their solution values.
- `model::JuMP.Model`: original model for which alternative solutions are found.
"""
function update_solutions!(
    results::AlternativeSolutions,
    state::Metaheuristics.State,
    subBest::Vector{Any},
    initial_solution::OrderedDict{VariableRef,Float64},
    fixed_variables::Dict{MOI.VariableIndex,Float64},
    model::JuMP.Model,
)
    if !state.stop
        throw(
            ErrorException(
                "Metaheuristic state `state` not terminated when trying to read results.",
            ),
        )
    end

    # Loop over the best solutions of each subpopulation.
    for best_solution in subBest
        solution = Dict{VariableRef,Float64}()
        index_map = Dict{Int64,Int64}()
        # Add all new results
        for (i, (k, _)) in enumerate(initial_solution)
            solution[k] = best_solution.x[i]
            index_map[k.index.value] = i
        end
        # Add values of fixed variables.
        for (k, v) in fixed_variables
            solution[JuMP.VariableRef(model, k)] = v
        end

        push!(results.solutions, solution)

        # Retrieve objective value to original problem.
        objective_value = extract_objective(
            JuMP.objective_function(model),
            best_solution.x,
            index_map,
            fixed_variables,
        )
        push!(results.objective_values, objective_value)
    end
end
