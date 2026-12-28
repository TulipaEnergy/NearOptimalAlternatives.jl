export create_alternative_generating_problem!, update_objective_function!

"""
Maps each `modeling_method` symbol to its corresponding update function, called on every
iteration after the first to pick the next direction. Used by `update_objective_function!`
to dynamically select the appropriate function based on the method specified in
`create_alternative_generating_problem!`.
"""
const METHOD_DISPATCH_UPDATE = Dict{Symbol,Function}(
    :HSJ => HSJ_update!,
    :Spores => Spores_update!,
    :Min_Max_Variables => Min_Max_Variables_update!,
    :Random_Vector => Random_Vector_update!,
    :Directionally_Weighted_Variables => DWV_update!,
    :Max_Distance => Dist_update!,
)

"""
Maps each `modeling_method` symbol to its corresponding initial-direction function, called
once to pick the first direction. Used by `create_alternative_generating_problem!` to
dynamically select the appropriate function based on the specified method.
"""
const METHOD_DISPATCH_INITIAL = Dict{Symbol,Function}(
    :HSJ => HSJ_initial!,
    :Spores => Spores_initial!,
    :Min_Max_Variables => Min_Max_Variables_initial!,
    :Random_Vector => Random_Vector_initial!,
    :Directionally_Weighted_Variables => DWV_initial!,
    :Max_Distance => Dist_initial!,
)

"""
    create_alternative_generating_problem!(
      model::JuMP.Model,
      optimality_gap::Float64,
      fixed_variables::Vector{VariableRef},
      variables::AbstractArray{T,N},
      weights::Vector{Float64};
      method::Symbol = :HSJ,
      metric::Distances.SemiMetric = SqEuclidean(),
    ) where {T<:Union{VariableRef,AffExpr},N}

Transform a JuMP model into a model solving its corresponding modelling-for-generating-alternatives problem.

# Arguments
- `model::JuMP.Model`: a solved JuMP model for which alternatives are generated.
- `optimality_gap::Float64`: the maximum percentage deviation (>= 0) an alternative may have compared to the optimal solution.
- `fixed_variables::Vector{VariableRef}=[]`: a subset of all variables of `model` that are not allowed to be changed when seeking for alternatives.
- `variables::AbstractArray{T,N}`: the variables of `model` for which are considered when generating alternatives.
- `weights::Vector{Float64}`: a vector of weights used to update the objective function.
- `method::Symbol = :HSJ`: the method used to model the problem for generating alternatives.
- `metric::Distances.SemiMetric = SqEuclidean()`: the metric used to maximise the difference between alternatives and the optimal solution.
"""
function create_alternative_generating_problem!(
    model::JuMP.Model,
    optimality_gap::Float64,
    fixed_variables::Vector{VariableRef},
    variables::AbstractArray{T,N};
    weights::Vector{Float64} = zeros(length(variables)),
    modeling_method::Symbol = :Max_Distance,
    metric::Distances.SemiMetric = SqEuclidean(),
) where {T<:Union{VariableRef,AffExpr},N}
    initial_objective_value = objective_value(model)
    initial_objective = objective_function(model)
    initial_objective_sense = objective_sense(model)

    # get random variables to minimize and maximize where there is no overlap between minimizing and maximizing
    @info "Creating the new objective function"

    f = get(METHOD_DISPATCH_INITIAL, modeling_method) do
        throw(ArgumentError("Method $modeling_method is not supported."))
    end

    f(model, variables, fixed_variables; weights = weights, metric = metric)

    @info "Adding the initial objective function as the optimality gap constraint to the model"
    # Constraint ensuring maximum difference in objective value to optimal solution. The sign of `initial_objective_value` is used to ensure that a negative `initial_objective_value` does not lead to an infeasible bound requiring a better than optimal solution.
    if initial_objective_sense == MAX_SENSE
        @constraint(
            model,
            optimality_gap_constraint,
            initial_objective ≥
            initial_objective_value * (1 - optimality_gap * sign(initial_objective_value))
        )
    else
        @constraint(
            model,
            optimality_gap_constraint,
            initial_objective ≤
            initial_objective_value * (1 + optimality_gap * sign(initial_objective_value))
        )
    end
end

"""
    update_objective_function!(
        model::JuMP.Model,
        variables::AbstractArray{T,N};
        weights::Vector{Float64} = zeros(length(variables)),
        modeling_method::Symbol = :Max_Distance,
        metric::Distances.SemiMetric = SqEuclidean(),
        initial_objective = nothing,
    ) where {T<:Union{VariableRef,AffExpr},N}
    )

Add a previously found solution to a modelling-for-generating-alternatives problem. Used for iteratively finding multiple alternative solutions.

# Arguments
- `model::JuMP.Model`: a solved JuMP model for which alternatives are generated.
- `variables::AbstractArray{T,N}`: the variables of `model` for which are considered when generating alternatives.
- `weights::Vector{Float64}`: a vector of weights used to update the objective function.
- `modeling_method::Symbol = :Max_Distance`: the method used to model the problem for generating alternatives.
- `metric::Distances.SemiMetric = SqEuclidean()`: the metric used to maximise the difference between alternatives and the optimal solution.
- `initial_objective`: the original objective before it was replaced for alternative generation. Passed to `:Directionally_Weighted_Variables` so weight signs come from the original coefficients.

"""
function update_objective_function!(
    model::JuMP.Model,
    variables::AbstractArray{T,N};
    weights::Vector{Float64} = zeros(length(variables)),
    modeling_method::Symbol = :Max_Distance,
    metric::Distances.SemiMetric = SqEuclidean(),
    initial_objective = nothing,
) where {T<:Union{VariableRef,AffExpr},N}
    f = get(METHOD_DISPATCH_UPDATE, modeling_method) do
        throw(ArgumentError("Method $modeling_method is not supported."))
    end
    if modeling_method === :Directionally_Weighted_Variables &&
       initial_objective !== nothing
        return f(
            model,
            variables;
            weights = weights,
            metric = metric,
            initial_objective = initial_objective,
        )
    end
    return f(model, variables; weights = weights, metric = metric)
end
