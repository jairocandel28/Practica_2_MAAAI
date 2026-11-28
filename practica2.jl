using Pkg
Pkg.add("DataFrames")
using DataFrames

using Pkg
Pkg.add("StatsBase")

using Pkg

Pkg.add([
    "MLJBase",
    "HypothesisTests",
    "Tables",
    "CategoricalArrays"
])
using CategoricalArrays

using Pkg
Pkg.add("MLJLinearModels")

using Statistics
using Random
using Pkg

Pkg.add("MLJ")
Pkg.add("MLJModelInterface")
using MLJ
import MLJModelInterface


# 1. PREPARACIÓN DE DATOS
## 1.1 Cargar el conjunto de datos

# directorio donde hemos descomprimido los datos
data_dir = joinpath(@__DIR__, "gas+sensor+array+drift+dataset+at+different+concentrations")

if !isdir(data_dir)
    error("No se encuentra la carpeta de los datos: $data_dir")
end

# relacion del codigo numerico con cada gas
const GAS_LABELS = Dict(
    1 => "Ethanol",
    2 => "Ethylene",
    3 => "Ammonia",
    4 => "Acetaldehyde",
    5 => "Acetone",
    6 => "Toluene"
)

## funcion para cargar un batch de datos

function loadGasBatch(filepath, batch_id)
    lines = readlines(filepath)
    n = length(lines)

    X = fill(NaN, n, 128)
    concentrations = Vector{Float64}(undef, n)
    gases = Vector{String}(undef, n)

    for (i, line) in enumerate(lines)
        tokens = split(line)
        metadata = split(tokens[1], ';')

        gases[i] = GAS_LABELS[parse(Int, metadata[1])]
        concentrations[i] = parse(Float64, metadata[2])

        for token in tokens[2:end]
            feature = split(token, ':')
            X[i, parse(Int, feature[1])] = parse(Float64, feature[2])
        end
    end

    #creamos una tabla para almacenar todos los datos 
    df = DataFrame(X, [Symbol("sensor_$j") for j in 1:128])
    insertcols!(df, 1,
        :batch => fill(batch_id, n),
        :concentration_ppmv => concentrations,
        :gas => gases
    )

    return df
end



## unificamos todos los batches

batch_files = ["batch$j.dat" for j in 1:10]

batch_datasets = [
    loadGasBatch(joinpath(data_dir, file), j)
    for (j, file) in enumerate(batch_files)]

data = vcat(batch_datasets...) ## unimos todos los batches en un solo dataset

println("Dataset completo: ", size(data))

# columnas de las 128 caracteristicas
feature_cols = [Symbol("sensor_$j") for j in 1:128]


## descripción del dataset

println("\n========== DESCRIPCION DEL DATASET ==========")
println("Instancias: ", nrow(data))
println("Caracteristicas: ", length(feature_cols))
println("Clases: ", length(unique(data.gas)))
println("Batches: ", length(unique(data.batch)))

println("\nDistribucion de clases:")
for gas in sort(unique(data.gas))
    println(gas, ": ", count(==(gas), data.gas))
end

println("\nDistribucion por batch:")
for batch in sort(unique(data.batch))
    println("Batch ", batch, ": ", count(==(batch), data.batch))
end


## 1.2 Análisis de valores faltantes

missing_by_feature = [
    count(isnan, data[!, col]) for col in feature_cols]

missing_total = sum(missing_by_feature)
missing_percentage = 100 * missing_total / (nrow(data) * length(feature_cols))

missing_by_batch = [
    sum(count(isnan, data[data.batch .== batch, col]) for col in feature_cols)
    for batch in sort(unique(data.batch))]

println("\n========== VALORES AUSENTES ==========")
println("Porcentaje global: ", missing_percentage, "%")
println("Porcentaje por variable: ", all(iszero, missing_by_feature) ? "0% en las 128 variables" : 100 .* missing_by_feature ./ nrow(data))
println("Valores ausentes por batch: ", missing_by_batch)

## 1.4 Partición temporal hold-out

# ultimo batch para test (aunque supone un 20% del total de instancias)
test_batch = maximum(data.batch)

train_data = data[data.batch .< test_batch, :]
test_data = data[data.batch .== test_batch, :]

println("\n========== PARTICION HOLDOUT ==========")

println("Batches de entrenamiento: ", sort(unique(train_data.batch)))
println("Batches de test: ", unique(test_data.batch))

println("Instancias de entrenamiento: ", nrow(train_data))
println("Instancias de test: ", nrow(test_data))

println("Porcentaje de test: ",
    round(100 * nrow(test_data) / nrow(data), digits=2), "%")


# 1.5 Validación cruzada 5-fold
cv_batches = sort(unique(train_data.batch))

folds = []

for i in 1:5

    # batches de entrenamiento
    train_batches_fold = cv_batches[1:i+3]

    # siguiente batch para validacion
    valid_batch = cv_batches[i+4]

    # separar las observaciones
    train_fold = train_data[
        [b in train_batches_fold for b in train_data.batch], :]

    valid_fold = train_data[
        train_data.batch .== valid_batch, :]

    # guardar la particion
    push!(
        folds,
        (train = train_fold, validation = valid_fold))
end

# Mostrar resultados
println("\n========== VALIDACION 5-FOLD ==========")

for (i, fold) in enumerate(folds)

    println("\nFold ", i)
    println("Batches entrenamiento: ", sort(unique(fold.train.batch)))
    println("Batch validacion: ", unique(fold.validation.batch))
    println("Instancias entrenamiento: ", nrow(fold.train))
    println("Instancias validacion: ", nrow(fold.validation))
end

## 1.6 Normalización de características

# nodo de normalizacion compatible con MLJ
mutable struct MinMaxNode <: MLJModelInterface.Unsupervised
end

# tipo de datos que recibe y devuelve
MLJModelInterface.input_scitype(::Type{<:MinMaxNode}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.output_scitype(::Type{<:MinMaxNode}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)


# aprender los minimos y maximos del entrenamiento
function MLJModelInterface.fit(::MinMaxNode, verbosity::Int, X)

    df = DataFrame(X)
    columnas = Symbol.(names(df))
    minimos = [minimum(df[!, c]) for c in columnas]
    maximos = [maximum(df[!, c]) for c in columnas]

    return (columnas, minimos, maximos), nothing, NamedTuple()
end


# aplicar la normalizacion utilizando los valores aprendidos
function MLJModelInterface.transform(::MinMaxNode, fitresult, Xnew)

    columnas, minimos, maximos = fitresult

    df = DataFrame(Xnew)

    for j in eachindex(columnas)
        rango = maximos[j] - minimos[j]
        df[!, columnas[j]] =
            (df[!, columnas[j]] .- minimos[j]) ./ (rango == 0 ? 1 : rango)
    end

    return df
end

# funcion para incorporar Min-Max a cualquier clasificador
minmax_pipeline(model) = MinMaxNode() |> model



# 2. MODELOS BASICOS Y SELECCION DE ATRIBUTOS
module FeatureFilters

using MLJBase, MLJModelInterface, Tables
using CategoricalArrays
using Statistics
using DataFrames
using StatsBase
using MLJLinearModels

# 2.1 Filtro ANOVA
mutable struct ANOVAFilter <: MLJModelInterface.Supervised
    k::Int
end

ANOVAFilter(; k::Int=64) = ANOVAFilter(k)

import MLJModelInterface: fit, transform,input_scitype, target_scitype, output_scitype

# calculamos la importancia de cada característica

function MLJModelInterface.fit(model::ANOVAFilter, verbosity::Int, X, y)

    Xmat = Float64.(MLJBase.matrix(X))

    n_features = size(Xmat, 2)
    classes = unique(y)

    fstats = zeros(Float64, n_features)

    for j in 1:n_features

        feature = Xmat[:, j]

        # agrupamos los valores segun el gas
        groups = [feature[y .== c] for c in classes]

        global_mean = mean(feature)

        # variabilidad entre grupos
        ss_between = sum(length(g) * (mean(g) - global_mean)^2 for g in groups)

        # variabilidad dentro de los grupos
        ss_within = sum(sum((g .- mean(g)).^2) for g in groups)

        # estadistico F
        if ss_within == 0
            fstats[j] = ss_between == 0 ? 0.0 : Inf
        else
            fstats[j] = (ss_between / (length(classes)-1)) /
                        (ss_within / (length(feature)-length(classes)))
        end
    end

    # seleccionamos las 64 mejores caracteristicas
    idxs = sortperm(fstats, rev=true)[1:model.k]

    feature_names = collect(Tables.columnnames(X))
    selected_names = feature_names[idxs]

    return ((idxs=idxs, selected_names=selected_names),
        nothing,
        (fstats=fstats, selected_features=selected_names))
end


# aplicamos el filtro a nuevos datos
function transform(model::ANOVAFilter, fitresult, X)

    Xmat = MLJBase.matrix(X)
    X_selected = Xmat[:, fitresult.idxs]

    return MLJBase.table(X_selected, names=fitresult.selected_names)
end

# Tipos de entrada y salida
input_scitype(::Type{<:ANOVAFilter}) = Table(Continuous)
target_scitype(::Type{<:ANOVAFilter}) = AbstractVector{<:Finite}
output_scitype(::Type{<:ANOVAFilter}) = Table(Continuous)


# 2.2 FILTRO PEARSON

mutable struct PearsonFilter <: MLJModelInterface.Supervised
    k::Int
end

PearsonFilter(; k::Int=64) = PearsonFilter(k)


# calculamos la correlacion de cada caracteristica con cada gas
function MLJModelInterface.fit(model::PearsonFilter, verbosity::Int, X, y)

    Xmat = Float64.(MLJBase.matrix(X))
    classes = unique(y)

    n_features = size(Xmat, 2)
    scores = zeros(Float64, n_features)

    for j in 1:n_features

        correlations = [cor(Xmat[:, j], Float64.(y .== c)) for c in classes]

        correlations = filter(isfinite, correlations)

        scores[j] = isempty(correlations) ? 0.0 :
                    maximum(abs.(correlations))
    end

    # seleccionamos las 64 mejores caracteristicas
    idxs = sortperm(scores, rev=true)[1:model.k]

    feature_names = collect(Tables.columnnames(X))
    selected_names = feature_names[idxs]

    return ((idxs=idxs, selected_names=selected_names),
        nothing,
        (scores=scores, selected_features=selected_names)
    )
end


# aplicamos el filtro a entrenamiento y validacion
function MLJModelInterface.transform(model::PearsonFilter, fitresult, X)

    Xmat = MLJBase.matrix(X)
    X_selected = Xmat[:, fitresult.idxs]

    return MLJBase.table(X_selected,names=fitresult.selected_names)
end


# tipos de entrada y salida
MLJModelInterface.input_scitype(::Type{<:PearsonFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(::Type{<:PearsonFilter}) =
    AbstractVector{<:MLJModelInterface.Finite}

MLJModelInterface.output_scitype(::Type{<:PearsonFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)



# 2.3 FILTRO SPEARMAN


mutable struct SpearmanFilter <: MLJModelInterface.Supervised
    k::Int
end

SpearmanFilter(; k::Int=64) = SpearmanFilter(k)

# calculamos la correlacion de Spearman
function MLJModelInterface.fit(model::SpearmanFilter, verbosity::Int, X, y)

    Xmat = Float64.(MLJBase.matrix(X))
    classes = unique(y)

    n_features = size(Xmat, 2)
    scores = zeros(Float64, n_features)

    for j in 1:n_features

        correlations = [StatsBase.corspearman(Xmat[:, j],Float64.(y .== c)) for c in classes]

        correlations = filter(isfinite, correlations)

        scores[j] = isempty(correlations) ? 0.0 :
                    maximum(abs.(correlations))
    end

    # seleccionamos las 64 mejores caracteristicas
    idxs = sortperm(scores, rev=true)[1:model.k]

    feature_names = collect(Tables.columnnames(X))
    selected_names = feature_names[idxs]

    return ((idxs=idxs, selected_names=selected_names),
        nothing,
        (scores=scores, selected_features=selected_names))
end


# aplicamos el filtro
function MLJModelInterface.transform(model::SpearmanFilter, fitresult, X)

    Xmat = MLJBase.matrix(X)
    X_selected = Xmat[:, fitresult.idxs]

    return MLJBase.table(X_selected,names=fitresult.selected_names)
end


# tipos de entrada y salida
MLJModelInterface.input_scitype(::Type{<:SpearmanFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(::Type{<:SpearmanFilter}) =
    AbstractVector{<:MLJModelInterface.Finite}

MLJModelInterface.output_scitype(::Type{<:SpearmanFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)


# 2.4 FILTRO KENDALL TAU

mutable struct KendallFilter <: MLJModelInterface.Supervised
    k::Int
end

KendallFilter(; k::Int=64) = KendallFilter(k)


# calculamos la correlacion de Kendall
function MLJModelInterface.fit(model::KendallFilter, verbosity::Int, X, y)

    Xmat = Float64.(MLJBase.matrix(X))
    classes = unique(y)

    n_features = size(Xmat, 2)
    scores = zeros(Float64, n_features)

    for j in 1:n_features

        correlations = [StatsBase.corkendall(Xmat[:, j],Float64.(y .== c)) for c in classes]

        correlations = filter(isfinite, correlations)

        scores[j] = isempty(correlations) ? 0.0 :
                    maximum(abs.(correlations))
    end

    # seleccionamos las 64 mejores caracteristicas
    idxs = sortperm(scores, rev=true)[1:model.k]

    feature_names = collect(Tables.columnnames(X))
    selected_names = feature_names[idxs]

    return ((idxs=idxs, selected_names=selected_names),
        nothing,
        (scores=scores, selected_features=selected_names))
end


# aplicamos el filtro
function MLJModelInterface.transform(model::KendallFilter, fitresult, X)

    Xmat = MLJBase.matrix(X)
    X_selected = Xmat[:, fitresult.idxs]

    return MLJBase.table(X_selected,names=fitresult.selected_names)
end


# tipos de entrada y salida
MLJModelInterface.input_scitype(::Type{<:KendallFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(::Type{<:KendallFilter}) =
    AbstractVector{<:MLJModelInterface.Finite}

MLJModelInterface.output_scitype(::Type{<:KendallFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)


# 2.5 FILTRO MUTUAL INFORMATION

mutable struct MutualInformationFilter <: MLJModelInterface.Supervised
    k::Int
    n_bins::Int
end

MutualInformationFilter(; k::Int=64, n_bins::Int=10) =
    MutualInformationFilter(k, n_bins)


# calculamos informacion mutua entre una caracteristica y el gas
function mutual_information(x, y)

    n = length(y)
    mi = 0.0

    for b in unique(x), c in unique(y)
        pxy = count((x .== b) .& (y .== c)) / n

        if pxy > 0
            px = count(==(b), x) / n
            py = count(==(c), y) / n
            mi += pxy * log(pxy / (px * py))
        end
    end

    return mi
end


# entrenamos el filtro
function MLJModelInterface.fit(
    model::MutualInformationFilter,
    verbosity::Int, X, y)

    Xmat = Float64.(MLJBase.matrix(X))

    n_features = size(Xmat, 2)
    scores = zeros(Float64, n_features)

    for j in 1:n_features

        feature = Xmat[:, j]

        # discretizamos la caracteristica en 10 intervalos
        edges = [quantile(feature, q) for q in range(0, 1, length=model.n_bins+1)]

        x_bins = [clamp(searchsortedlast(edges, v), 1, model.n_bins) for v in feature]

        # calculamos informacion mutua
        scores[j] = mutual_information(x_bins, y)
    end

    # seleccionamos las 64 mejores caracteristicas
    idxs = sortperm(scores, rev=true)[1:model.k]

    feature_names = collect(Tables.columnnames(X))
    selected_names = feature_names[idxs]

    return ((idxs=idxs, selected_names=selected_names),
        nothing,
        (scores=scores, selected_features=selected_names))
end


# aplicamos el filtro
function MLJModelInterface.transform(model::MutualInformationFilter, fitresult, X)

    Xmat = MLJBase.matrix(X)
    X_selected = Xmat[:, fitresult.idxs]

    return MLJBase.table(X_selected, names=fitresult.selected_names)
end


# tipos de entrada y salida
MLJModelInterface.input_scitype(
    ::Type{<:MutualInformationFilter}
) = MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(
    ::Type{<:MutualInformationFilter}
) = AbstractVector{<:MLJModelInterface.Finite}

MLJModelInterface.output_scitype(
    ::Type{<:MutualInformationFilter}
) = MLJModelInterface.Table(MLJModelInterface.Continuous)


# 2.6 FILTRO RFE CON LOGISTIC REGRESSION

mutable struct RFEFilter <: MLJModelInterface.Supervised
    k::Int
    step::Float64
end

RFEFilter(; k::Int=32, step::Float64=0.5) =
    RFEFilter(k, step)


# entrenamos RFE
function MLJModelInterface.fit(model::RFEFilter, verbosity::Int, X, y)

    df = DataFrame(X)
    selected_names = Symbol.(names(df))

    while length(selected_names) > model.k

        # caracteristicas actuales
        X_current = df[:, selected_names]

        # normalizamos para comparar correctamente los coeficientes
        for col in selected_names
            minimo = minimum(X_current[!, col])
            maximo = maximum(X_current[!, col])
            rango = maximo - minimo

            X_current[!, col] = (X_current[!, col] .- minimo) ./ (rango == 0 ? 1 : rango)
        end

        # entrenamos con Logistic Regression
        logistic = MLJLinearModels.LogisticClassifier(lambda=1.0)

        mach = MLJBase.machine(logistic, X_current, y)

        MLJBase.fit!(mach, verbosity=0)

        # obtenemos los coeficientes
        coefs = MLJBase.fitted_params(mach).coefs

        # importancia de cada caracteristica
        coef_dict = coefs isa NamedTuple ?
                    Dict(pairs(coefs)) : Dict(coefs)

        scores = [
            begin
                value = coef_dict[name]
                value isa Number ? abs(value) : sum(abs.(value))
            end
            for name in selected_names]

        # eliminamos el 50 % menos importante
        n_remove = min( max(1, floor(Int, model.step * length(selected_names))),
            length(selected_names) - model.k)

        removed = selected_names[sortperm(scores)[1:n_remove]]

        selected_names = filter(name -> !(name in removed), selected_names)
    end

    return ((selected_names=selected_names,),
        nothing,
        (selected_features=selected_names,))
end


# aplicamos el filtro
function MLJModelInterface.transform(model::RFEFilter, fitresult, X)

    df = DataFrame(X)

    return df[:, fitresult.selected_names]
end


# tipos de entrada y salida
MLJModelInterface.input_scitype(::Type{<:RFEFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(::Type{<:RFEFilter}) =
    AbstractVector{<:MLJModelInterface.Finite}

MLJModelInterface.output_scitype(::Type{<:RFEFilter}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)



end

