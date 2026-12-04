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
import MLJBase

Pkg.add([
    "MLJFlux",
    "Flux",
    "Optimisers"
])
using MLJFlux
import Flux
import Optimisers

Pkg.add(["MultivariateStats", "MLJMultivariateStatsInterface", "NearestNeighborModels"])
Random.seed!(104)

include("firmas.jl")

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
mutable struct ANOVAFilter <: MLJModelInterface.Deterministic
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

mutable struct PearsonFilter <: MLJModelInterface.Deterministic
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


mutable struct SpearmanFilter <: MLJModelInterface.Deterministic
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

mutable struct KendallFilter <: MLJModelInterface.Deterministic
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

mutable struct MutualInformationFilter <: MLJModelInterface.Deterministic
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

mutable struct RFEFilter <: MLJModelInterface.Deterministic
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


# Prepara las entradas y salidas de un DataFrame
function prepare_xy(df::DataFrame, feature_cols)
    X = select(df, feature_cols)
    y = categorical(df.gas)

    return X, y
end


# Calcula accuracy y macro-F1
function classification_metrics(y_true, y_pred)
    classes = levels(y_true)

    accuracy_value = mean(y_pred .== y_true)

    f1_by_class = [
        begin
            tp = sum((y_pred .== class) .& (y_true .== class))
            fp = sum((y_pred .== class) .& (y_true .!= class))
            fn = sum((y_pred .!= class) .& (y_true .== class))

            precision = tp + fp == 0 ? 0.0 : tp / (tp + fp)
            recall = tp + fn == 0 ? 0.0 : tp / (tp + fn)

            precision + recall == 0 ?
                0.0 :
                2 * precision * recall / (precision + recall)
        end
        for class in classes
    ]

    return (
        accuracy = accuracy_value,
        macro_f1 = mean(f1_by_class)
    )
end


# Evalúa cualquier modelo o pipeline en los cinco folds
function evaluate_pipeline(
    model,
    folds,
    feature_cols;
    model_name::String="modelo"
)
    results = DataFrame(
        model = String[],
        fold = Int[],
        validation_batch = Int[],
        accuracy = Float64[],
        macro_f1 = Float64[]
    )

    for (fold_number, fold) in enumerate(folds)
        X_train_fold, y_train_fold =
            prepare_xy(fold.train, feature_cols)

        X_valid_fold, y_valid_fold =
            prepare_xy(fold.validation, feature_cols)

        levels!(y_valid_fold, levels(y_train_fold))

        mach = MLJ.machine(
            deepcopy(model),
            X_train_fold,
            y_train_fold
        )

        MLJ.fit!(mach, verbosity=0)

        predictions = predict_mode(
            mach,
            X_valid_fold
        )

        metrics = classification_metrics(
            y_valid_fold,
            predictions
        )

        push!(
            results,
            (
                model_name,
                fold_number,
                first(unique(fold.validation.batch)),
                metrics.accuracy,
                metrics.macro_f1
            )
        )
    end

    return results
end


function evaluate_filtered_pipeline(
    classifier,
    filter_model,
    folds,
    feature_cols;
    model_name::String="modelo"
)
    results = DataFrame(
        model = String[],
        fold = Int[],
        validation_batch = Int[],
        accuracy = Float64[],
        macro_f1 = Float64[]
    )

    for (fold_number, fold) in enumerate(folds)

        # Preparar entrenamiento y validación
        X_train_fold, y_train_fold =
            prepare_xy(fold.train, feature_cols)

        X_valid_fold, y_valid_fold =
            prepare_xy(fold.validation, feature_cols)

        levels!(y_valid_fold, levels(y_train_fold))

        # 1. Ajustar Min-Max únicamente con entrenamiento
        minmax_mach = MLJ.machine(
            MinMaxNode(),
            X_train_fold
        )

        MLJ.fit!(minmax_mach, verbosity=0)

        X_train_normalized = MLJ.transform(
            minmax_mach,
            X_train_fold
        )

        X_valid_normalized = MLJ.transform(
            minmax_mach,
            X_valid_fold
        )

        # 2. Ajustar el filtro usando solo el entrenamiento
        filter_mach = MLJ.machine(
            deepcopy(filter_model),
            X_train_normalized,
            y_train_fold
        )

        MLJ.fit!(filter_mach, verbosity=0)

        X_train_filtered = MLJ.transform(
            filter_mach,
            X_train_normalized
        )

        X_valid_filtered = MLJ.transform(
            filter_mach,
            X_valid_normalized
        )

        # 3. Entrenar el clasificador
        classifier_mach = MLJ.machine(
            deepcopy(classifier),
            X_train_filtered,
            y_train_fold
        )

        MLJ.fit!(classifier_mach, verbosity=0)

        predictions = classifier isa MLJLIBSVMInterface.SVC ?
            MLJ.predict(classifier_mach, X_valid_filtered) :
            MLJ.predict_mode(classifier_mach, X_valid_filtered)


        metrics = classification_metrics(
            y_valid_fold,
            predictions
        )

        push!(
            results,
            (
                model_name,
                fold_number,
                first(unique(fold.validation.batch)),
                metrics.accuracy,
                metrics.macro_f1
            )
        )
    end

    return results
end


PCA = MLJ.@load PCA pkg=MultivariateStats verbosity=0

function evaluate_pca_pipeline(
    classifier,
    filter_model,
    folds,
    feature_cols;
    maxoutdim::Int=32,
    variance_ratio::Float64=0.95,
    model_name::String="modelo con PCA"
)
    results = DataFrame(
        model=String[],
        fold=Int[],
        validation_batch=Int[],
        accuracy=Float64[],
        macro_f1=Float64[],
        pca_components=Int[]
    )

    for (fold_number, fold) in enumerate(folds)

        # Preparar entrenamiento y validación
        X_train_fold, y_train_fold =
            prepare_xy(fold.train, feature_cols)

        X_valid_fold, y_valid_fold =
            prepare_xy(fold.validation, feature_cols)

        levels!(y_valid_fold, levels(y_train_fold))

        # 1. Normalización Min-Max, ajustada solo con entrenamiento
        minmax_mach = MLJ.machine(
            MinMaxNode(),
            X_train_fold
        )

        MLJ.fit!(minmax_mach, verbosity=0)

        X_train_processed = MLJ.transform(
            minmax_mach,
            X_train_fold
        )

        X_valid_processed = MLJ.transform(
            minmax_mach,
            X_valid_fold
        )

        # 2. Filtrado opcional, ajustado solo con entrenamiento
        if filter_model !== nothing
            filter_mach = MLJ.machine(
                deepcopy(filter_model),
                X_train_processed,
                y_train_fold
            )

            MLJ.fit!(filter_mach, verbosity=0)

            X_train_processed = MLJ.transform(
                filter_mach,
                X_train_processed
            )

            X_valid_processed = MLJ.transform(
                filter_mach,
                X_valid_processed
            )
        end

        # 3. PCA, ajustado solo con entrenamiento
        pca_model = PCA(
            maxoutdim=maxoutdim,
            variance_ratio=variance_ratio
        )

        pca_mach = MLJ.machine(
            pca_model,
            X_train_processed
        )

        MLJ.fit!(pca_mach, verbosity=0)

        X_train_pca = MLJ.transform(
            pca_mach,
            X_train_processed
        )

        X_valid_pca = MLJ.transform(
            pca_mach,
            X_valid_processed
        )

        # Número real de componentes retenidos
        num_components = size(
            MLJBase.matrix(X_train_pca),
            2
        )

        # 4. Entrenamiento del clasificador
        classifier_mach = MLJ.machine(
            deepcopy(classifier),
            X_train_pca,
            y_train_fold
        )

        MLJ.fit!(classifier_mach, verbosity=0)

        predictions = classifier isa MLJLIBSVMInterface.SVC ?
            MLJ.predict(classifier_mach, X_valid_pca) :
            MLJ.predict_mode(classifier_mach, X_valid_pca)

        metrics = classification_metrics(
            y_valid_fold,
            predictions
        )

        push!(
            results,
            (
                model_name,
                fold_number,
                first(unique(fold.validation.batch)),
                metrics.accuracy,
                metrics.macro_f1,
                num_components
            )
        )
    end

    return results
end


LDA = MLJ.@load LDA pkg=MultivariateStats verbosity=0

function evaluate_lda_pipeline(
    classifier,
    filter_model,
    folds,
    feature_cols;
    outdim::Int=0,
    model_name::String="modelo con LDA"
)
    results = DataFrame(
        model=String[],
        fold=Int[],
        validation_batch=Int[],
        accuracy=Float64[],
        macro_f1=Float64[],
        lda_components=Int[]
    )

    for (fold_number, fold) in enumerate(folds)

        # Preparar entrenamiento y validación
        X_train_fold, y_train_fold =
            prepare_xy(fold.train, feature_cols)

        X_valid_fold, y_valid_fold =
            prepare_xy(fold.validation, feature_cols)

        levels!(y_valid_fold, levels(y_train_fold))

        # 1. Ajustar Min-Max únicamente con entrenamiento
        minmax_mach = MLJ.machine(
            MinMaxNode(),
            X_train_fold
        )

        MLJ.fit!(minmax_mach, verbosity=0)

        X_train_processed = MLJ.transform(
            minmax_mach,
            X_train_fold
        )

        X_valid_processed = MLJ.transform(
            minmax_mach,
            X_valid_fold
        )

        # 2. Aplicar el filtro, si existe
        if filter_model !== nothing
            filter_mach = MLJ.machine(
                deepcopy(filter_model),
                X_train_processed,
                y_train_fold
            )

            MLJ.fit!(filter_mach, verbosity=0)

            X_train_processed = MLJ.transform(
                filter_mach,
                X_train_processed
            )

            X_valid_processed = MLJ.transform(
                filter_mach,
                X_valid_processed
            )
        end

        # 3. Ajustar LDA solo con entrenamiento
        lda_model = LDA(
            outdim=outdim,
            regcoef=1e-6
        )

        lda_mach = MLJ.machine(
            lda_model,
            X_train_processed,
            y_train_fold
        )

        MLJ.fit!(lda_mach, verbosity=0)

        X_train_lda = MLJ.transform(
            lda_mach,
            X_train_processed
        )

        X_valid_lda = MLJ.transform(
            lda_mach,
            X_valid_processed
        )

        # Número real de componentes generados por LDA
        num_components = size(
            MLJBase.matrix(X_train_lda),
            2
        )

        # 4. Entrenar el clasificador sobre la proyección LDA
        classifier_mach = MLJ.machine(
            deepcopy(classifier),
            X_train_lda,
            y_train_fold
        )

        MLJ.fit!(classifier_mach, verbosity=0)

        predictions = classifier isa MLJLIBSVMInterface.SVC ?
            MLJ.predict(classifier_mach, X_valid_lda) :
            MLJ.predict_mode(classifier_mach, X_valid_lda)

        metrics = classification_metrics(
            y_valid_fold,
            predictions
        )

        push!(
            results,
            (
                model_name,
                fold_number,
                first(unique(fold.validation.batch)),
                metrics.accuracy,
                metrics.macro_f1,
                num_components
            )
        )
    end

    return results
end


ICA = MLJ.@load ICA pkg=MultivariateStats verbosity=0

function evaluate_ica_pipeline(
    classifier,
    filter_model,
    folds,
    feature_cols;
    outdim::Int=32,
    maxiter::Int=500,
    tol::Float64=1e-5,
    model_name::String="modelo con ICA"
)
    results = DataFrame(
        model=String[],
        fold=Int[],
        validation_batch=Int[],
        accuracy=Float64[],
        macro_f1=Float64[],
        ica_components=Int[]
    )

    for (fold_number, fold) in enumerate(folds)

        # Preparar entrenamiento y validación
        X_train_fold, y_train_fold =
            prepare_xy(fold.train, feature_cols)

        X_valid_fold, y_valid_fold =
            prepare_xy(fold.validation, feature_cols)

        levels!(y_valid_fold, levels(y_train_fold))

        # 1. Ajustar Min-Max únicamente con entrenamiento
        minmax_mach = MLJ.machine(
            MinMaxNode(),
            X_train_fold
        )

        MLJ.fit!(minmax_mach, verbosity=0)

        X_train_processed = MLJ.transform(
            minmax_mach,
            X_train_fold
        )

        X_valid_processed = MLJ.transform(
            minmax_mach,
            X_valid_fold
        )

        # 2. Aplicar el filtro, si existe
        if filter_model !== nothing
            filter_mach = MLJ.machine(
                deepcopy(filter_model),
                X_train_processed,
                y_train_fold
            )

            MLJ.fit!(filter_mach, verbosity=0)

            X_train_processed = MLJ.transform(
                filter_mach,
                X_train_processed
            )

            X_valid_processed = MLJ.transform(
                filter_mach,
                X_valid_processed
            )
        end

        # No se pueden pedir más componentes que variables disponibles
        number_features = size(
            MLJBase.matrix(X_train_processed),
            2
        )

        actual_outdim = min(outdim, number_features)

        # 3. Ajustar ICA solo con entrenamiento
        ica_model = ICA(
            outdim=actual_outdim,
            alg=:fastica,
            fun=:gaus,
            do_whiten=true,
            maxiter=maxiter,
            tol=tol
        )

        ica_mach = MLJ.machine(
            ica_model,
            X_train_processed
        )

        MLJ.fit!(ica_mach, verbosity=0)

        X_train_ica = MLJ.transform(
            ica_mach,
            X_train_processed
        )

        X_valid_ica = MLJ.transform(
            ica_mach,
            X_valid_processed
        )

        # Número real de componentes obtenidos
        num_components = size(
            MLJBase.matrix(X_train_ica),
            2
        )

        # 4. Entrenar el clasificador sobre la proyección ICA
        classifier_mach = MLJ.machine(
            deepcopy(classifier),
            X_train_ica,
            y_train_fold
        )

        MLJ.fit!(classifier_mach, verbosity=0)

        predictions = classifier isa MLJLIBSVMInterface.SVC ?
            MLJ.predict(classifier_mach, X_valid_ica) :
            MLJ.predict_mode(classifier_mach, X_valid_ica)

        metrics = classification_metrics(
            y_valid_fold,
            predictions
        )

        push!(
            results,
            (
                model_name,
                fold_number,
                first(unique(fold.validation.batch)),
                metrics.accuracy,
                metrics.macro_f1,
                num_components
            )
        )
    end

    return results
end


println()


# KNN

# Cargamos el clasificador KNN de MLJ
KNNClassifier = MLJ.@load KNNClassifier pkg=NearestNeighborModels verbosity=0

valores_k = [1, 10, 20]

resultados_knn = vcat([
    begin
        modelo = KNNClassifier(K=k)
        pipeline = MinMaxNode() |> modelo

        evaluate_pipeline(
            pipeline,
            folds,
            feature_cols;
            model_name="KNN k=$k sin filtro"
        )
    end
    for k in valores_k
]...)


resumen_knn = combine(
    groupby(resultados_knn, :model),
    :accuracy => mean => :accuracy_media,
    :accuracy => std => :accuracy_desviacion,
    :macro_f1 => mean => :macro_f1_media,
    :macro_f1 => std => :macro_f1_desviacion
)

sort!(resumen_knn, :macro_f1_media, rev=true)

show(resumen_knn)
println()


# SVM

# SVMClassifier ya está definido en firmas.jl
valores_C = [0.1, 0.5, 1.0]

resultados_svm = vcat([
    begin
        modelo = SVMClassifier(cost=C)

        evaluate_pipeline(
            MinMaxNode() |> modelo,
            folds,
            feature_cols;
            model_name="SVM RBF C=$C sin filtro"
        )
    end
    for C in valores_C
]...)


resumen_svm = combine(
    groupby(resultados_svm, :model),
    :accuracy => mean => :accuracy_media,
    :accuracy => std => :accuracy_desviacion,
    :macro_f1 => mean => :macro_f1_media,
    :macro_f1 => std => :macro_f1_desviacion
)

sort!(
    resumen_svm,
    :macro_f1_media,
    rev=true
)

show(
    stdout,
    resumen_svm;
    allrows=true,
    allcols=true,
    truncate=0
)
println()


# MLP

# Clasificador neuronal compatible con MLJ
NeuralNetworkClassifier = MLJ.@load NeuralNetworkClassifier pkg=MLJFlux verbosity=0

arquitecturas_mlp = [
    (
        nombre = "MLP [50]",
        hidden = (50,)
    ),
    (
        nombre = "MLP [100]",
        hidden = (100,)
    ),
    (
        nombre = "MLP [100, 50]",
        hidden = (100, 50)
    )
]

resultados_mlp = vcat([
    begin
        modelo = NeuralNetworkClassifier(
            builder = MLJFlux.MLP(
                hidden=config.hidden,
                σ=Flux.relu
            ),
            optimiser = Optimisers.Adam(0.001),
            batch_size = 64,
            epochs = 100,
            rng = Random.MersenneTwister(104)
        )

        pipeline = MinMaxNode() |> modelo

        evaluate_pipeline(
            pipeline,
            folds,
            feature_cols;
            model_name="$(config.nombre) sin filtro"
        )
    end
    for config in arquitecturas_mlp
]...)



resumen_mlp = combine(
    groupby(resultados_mlp, :model),
    :accuracy => mean => :accuracy_media,
    :accuracy => std => :accuracy_desviacion,
    :macro_f1 => mean => :macro_f1_media,
    :macro_f1 => std => :macro_f1_desviacion
)

sort!(
    resumen_mlp,
    :macro_f1_media,
    rev=true
)

show(
    stdout,
    resumen_mlp;
    allrows=true,
    allcols=true,
    truncate=0
)
println()


mlp_50 = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(
        hidden=(50,),
        σ=Flux.relu
    ),
    optimiser=Optimisers.Adam(0.001),
    batch_size=64,
    epochs=100,
    rng=Random.MersenneTwister(104)
)

resultados_anova = evaluate_pca_pipeline(
    mlp_50,
    FeatureFilters.ANOVAFilter(k=64),
    folds,
    feature_cols;
    maxoutdim=32,
    variance_ratio=0.95,
    model_name="ANOVA + PCA + MLP [50]"
)


resultados_pearson = evaluate_filtered_pipeline(
    KNNClassifier(K=10),
    FeatureFilters.PearsonFilter(k=64),
    folds,
    feature_cols;
    model_name="Pearson + KNN k=10"
)


resultados_spearman = evaluate_filtered_pipeline(
    SVMClassifier(cost=0.5),
    FeatureFilters.SpearmanFilter(k=64),
    folds,
    feature_cols;
    model_name="Spearman + SVM C=0.5"
)


resultados_kendall = evaluate_filtered_pipeline(
    KNNClassifier(K=1),
    FeatureFilters.KendallFilter(k=64),
    folds,
    feature_cols;
    model_name="Kendall + KNN k=1"
)


mlp_100 = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(
        hidden=(100,),
        σ=Flux.relu
    ),
    optimiser=Optimisers.Adam(0.001),
    batch_size=64,
    epochs=100,
    rng=Random.MersenneTwister(104)
)

resultados_mutual_information = evaluate_lda_pipeline(
    mlp_100,
    FeatureFilters.MutualInformationFilter(
        k=64,
        n_bins=10
    ),
    folds,
    feature_cols;
    outdim=0,
    model_name="Mutual Information + LDA + MLP [100]"
)


resultados_rfe = evaluate_ica_pipeline(
    SVMClassifier(cost=1.0),
    FeatureFilters.RFEFilter(
        k=5,
        step=0.5
    ),
    folds,
    feature_cols;
    outdim=2,
    maxiter=5000,
    tol=1e-2,
    model_name="RFE 5 + ICA 2 + SVM C=1.0"
)


columnas_comunes = [
    :model,
    :fold,
    :validation_batch,
    :accuracy,
    :macro_f1
]

resultados_tecnicas = vcat(
    select(resultados_anova, columnas_comunes),
    select(resultados_pearson, columnas_comunes),
    select(resultados_spearman, columnas_comunes),
    select(resultados_kendall, columnas_comunes),
    select(resultados_mutual_information, columnas_comunes),
    select(resultados_rfe, columnas_comunes)
)


resumen_tecnicas = combine(
    groupby(resultados_tecnicas, :model),
    :accuracy => mean => :accuracy_media,
    :accuracy => std => :accuracy_desviacion,
    :macro_f1 => mean => :macro_f1_media,
    :macro_f1 => std => :macro_f1_desviacion
)

sort!(
    resumen_tecnicas,
    :macro_f1_media,
    rev=true
)

show(
    stdout,
    resumen_tecnicas;
    allrows=true,
    allcols=true,
    truncate=0
)
println()


# --- Modelos de Ensemble ---

Pkg.add(["DecisionTree", "MLJDecisionTreeInterface", "EvoTrees"])

AdaBoostStumpClassifier = MLJ.@load AdaBoostStumpClassifier pkg=DecisionTree verbosity=0
EvoTreeClassifier       = MLJ.@load EvoTreeClassifier pkg=EvoTrees verbosity=0

function resumir_resultados(resultados)
    resumen = combine(
        groupby(resultados, :model),
        :accuracy => mean => :accuracy_media,
        :accuracy => std  => :accuracy_desviacion,
        :macro_f1 => mean => :macro_f1_media,
        :macro_f1 => std  => :macro_f1_desviacion
    )
    sort!(resumen, :macro_f1_media, rev=true)
    return resumen
end


# - Bagging: kNN(k = 5), con 10 y 50 estimadores.
modelos_ensemble = [
    ("Bagging KNN k=5 (10 est.)",
        EnsembleModel(KNNClassifier(K=5); n=10, bagging_fraction=0.8,
                      rng=Random.MersenneTwister(104))),

    ("Bagging KNN k=5 (50 est.)",
        EnsembleModel(KNNClassifier(K=5); n=50, bagging_fraction=0.8,
                      rng=Random.MersenneTwister(104))),
# - AdaBoost: 5 clasificadores
    ("AdaBoost 5 stumps",
        AdaBoostStumpClassifier(n_iter=5, rng=Random.MersenneTwister(104))),

# - EvoTree: 50 y 100 estimadores con learning rate 0.2
    ("EvoTree 50 arboles",
        EvoTreeClassifier(nrounds=50, eta=0.2, rng=104)),

    ("EvoTree 100 arboles",
        EvoTreeClassifier(nrounds=100, eta=0.2, rng=104))
]


# 3.1 Ensembles sin reduccion
resultados_ensemble_sin = vcat([
    evaluate_pipeline(
        MinMaxNode() |> modelo,
        folds,
        feature_cols;
        model_name="$nombre sin reduccion"
    )
    for (nombre, modelo) in modelos_ensemble
]...)


# 3.2 Ensembles con PCA (95 %)
resultados_ensemble_pca = vcat([
    select(
        evaluate_pca_pipeline(
            modelo,
            nothing,            # sin filtro previo
            folds,
            feature_cols;
            maxoutdim=0,        # 0 = sin limite, manda variance_ratio
            variance_ratio=0.95,
            model_name="$nombre + PCA 95%"
        ),
        columnas_comunes
    )
    for (nombre, modelo) in modelos_ensemble
]...)


resultados_ensemble = vcat(resultados_ensemble_sin, resultados_ensemble_pca)

resumen_ensemble = resumir_resultados(resultados_ensemble)

println("\n========== ENSEMBLES (CV 5-FOLD) ==========")
show(stdout, resumen_ensemble; allrows=true, allcols=true, truncate=0)
println()



# --- EVALUACIÓN FINAL ---

# ==============================================================================
# 4. EVALUACION FINAL SOBRE TEST
# ==============================================================================

# 4.1 Reconstruccion de todas las configuraciones evaluadas en la CV
# Cada entrada: nombre usado en la CV => funcion (folds, nombre) -> resultados

crear_mlp(hidden) = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(hidden=hidden, σ=Flux.relu),
    optimiser=Optimisers.Adam(0.001),
    batch_size=64,
    epochs=100,
    rng=Random.MersenneTwister(104)
)

evaluadores = Dict{String, Function}()

for k in valores_k
    evaluadores["KNN k=$k sin filtro"] = (f, n) ->
        evaluate_pipeline(MinMaxNode() |> KNNClassifier(K=k), f, feature_cols; model_name=n)
end

for C in valores_C
    evaluadores["SVM RBF C=$C sin filtro"] = (f, n) ->
        evaluate_pipeline(MinMaxNode() |> SVMClassifier(cost=C), f, feature_cols; model_name=n)
end

for config in arquitecturas_mlp
    evaluadores["$(config.nombre) sin filtro"] = (f, n) ->
        evaluate_pipeline(MinMaxNode() |> crear_mlp(config.hidden), f, feature_cols; model_name=n)
end

evaluadores["ANOVA + PCA + MLP [50]"] = (f, n) ->
    evaluate_pca_pipeline(crear_mlp((50,)), FeatureFilters.ANOVAFilter(k=64), f, feature_cols;
        maxoutdim=32, variance_ratio=0.95, model_name=n)

evaluadores["Pearson + KNN k=10"] = (f, n) ->
    evaluate_filtered_pipeline(KNNClassifier(K=10), FeatureFilters.PearsonFilter(k=64), f, feature_cols;
        model_name=n)

evaluadores["Spearman + SVM C=0.5"] = (f, n) ->
    evaluate_filtered_pipeline(SVMClassifier(cost=0.5), FeatureFilters.SpearmanFilter(k=64), f, feature_cols;
        model_name=n)

evaluadores["Kendall + KNN k=1"] = (f, n) ->
    evaluate_filtered_pipeline(KNNClassifier(K=1), FeatureFilters.KendallFilter(k=64), f, feature_cols;
        model_name=n)

evaluadores["Mutual Information + LDA + MLP [100]"] = (f, n) ->
    evaluate_lda_pipeline(crear_mlp((100,)), FeatureFilters.MutualInformationFilter(k=64, n_bins=10),
        f, feature_cols; outdim=0, model_name=n)

evaluadores["RFE 5 + ICA 2 + SVM C=1.0"] = (f, n) ->
    evaluate_ica_pipeline(SVMClassifier(cost=1.0), FeatureFilters.RFEFilter(k=5, step=0.5),
        f, feature_cols; outdim=2, maxiter=5000, tol=1e-2, model_name=n)

for (nombre, modelo) in modelos_ensemble
    evaluadores["$nombre sin reduccion"] = (f, n) ->
        evaluate_pipeline(MinMaxNode() |> modelo, f, feature_cols; model_name=n)

    evaluadores["$nombre + PCA 95%"] = (f, n) ->
        evaluate_pca_pipeline(modelo, nothing, f, feature_cols;
            maxoutdim=0, variance_ratio=0.95, model_name=n)
end


# 4.2 Seleccion automatica del mejor modelo de cada tipo segun la CV

function tipo_modelo(nombre)
    occursin("Bagging", nombre)  && return "Bagging"    # antes que KNN
    occursin("AdaBoost", nombre) && return "AdaBoost"
    occursin("EvoTree", nombre)  && return "EvoTree"
    occursin("MLP", nombre)      && return "MLP"
    occursin("SVM", nombre)      && return "SVM"
    occursin("KNN", nombre)      && return "KNN"
    return "Otro"
end

resumen_cv = vcat(resumen_knn, resumen_svm, resumen_mlp, resumen_tecnicas, resumen_ensemble)
resumen_cv.tipo = tipo_modelo.(resumen_cv.model)

mejores_cv = combine(groupby(resumen_cv, :tipo)) do g
    g[argmax(g.macro_f1_media), :]
end

tipos_finales = ["KNN", "SVM", "MLP", "Bagging", "AdaBoost"]
mejores_cv = filter(row -> row.tipo in tipos_finales, mejores_cv)

println("\n========== MEJOR CONFIGURACION DE CADA TIPO (CV) ==========")
show(stdout, mejores_cv; allrows=true, allcols=true, truncate=0)
println()


# 4.3 Entrenamiento con todos los batches de entrenamiento y evaluacion en test
# Un unico "fold": entrenamiento = batches 1-9, validacion = test
fold_final = [(train = train_data, validation = test_data)]

resultados_test = vcat([
    begin
        println("Evaluando en test: $nombre")
        select(evaluadores[nombre](fold_final, nombre), columnas_comunes)
    end
    for nombre in mejores_cv.model
]...)

# Comparacion CV frente a test (deriva temporal)
comparacion = innerjoin(
    select(mejores_cv, :tipo, :model, :macro_f1_media => :macro_f1_cv),
    select(resultados_test, :model, :accuracy => :accuracy_test, :macro_f1 => :macro_f1_test),
    on = :model
)
comparacion.diferencia_f1 = comparacion.macro_f1_test .- comparacion.macro_f1_cv
sort!(comparacion, :macro_f1_test, rev=true)

println("\n========== RESULTADOS EN TEST ==========")
show(stdout, comparacion; allrows=true, allcols=true, truncate=0)
println()  

# ==============================================================================
# 4.4 MODELOS COMPUESTOS (evaluacion en test)
# ==============================================================================

Pkg.add(["XGBoost", "MLJXGBoostInterface", "LightGBM", "CatBoost"])
using StatsBase

RandomForestClassifier = MLJ.@load RandomForestClassifier pkg=DecisionTree verbosity=0
XGBoostClassifier      = MLJ.@load XGBoostClassifier pkg=XGBoost verbosity=0
LGBMClassifier         = MLJ.@load LGBMClassifier pkg=LightGBM verbosity=0
CatBoostClassifier     = MLJ.@load CatBoostClassifier pkg=CatBoost verbosity=0
ProbabilisticSVC       = MLJ.@load ProbabilisticSVC pkg=LIBSVM verbosity=0


# Hard Voting: el entrenamiento se divide en 3 particiones (semilla 104),
# se entrena un SVM en cada una y se vota por mayoria
function evaluate_hard_voting(
    classifier,
    train_df,
    test_df,
    feature_cols;
    n_particiones::Int=3,
    semilla::Int=104,
    model_name::String="Hard Voting"
)
    X_train, y_train = prepare_xy(train_df, feature_cols)
    X_test,  y_test  = prepare_xy(test_df, feature_cols)
    levels!(y_test, levels(y_train))

      
    minmax_mach = MLJ.machine(MinMaxNode(), X_train)
    MLJ.fit!(minmax_mach, verbosity=0)
    X_train_norm = MLJ.transform(minmax_mach, X_train)
    X_test_norm  = MLJ.transform(minmax_mach, X_test)

    # 3 particiones del entrenamiento
    fracciones = fill(1 / n_particiones, n_particiones - 1)
    particiones = MLJ.partition(1:nrow(train_df), fracciones...;
        shuffle=true, rng=semilla, stratify=y_train)

    # un SVM por particion; cada uno predice el test
    votos = hcat([
        begin
            mach = MLJ.machine(deepcopy(classifier), X_train_norm[idx, :], y_train[idx])
            MLJ.fit!(mach, verbosity=0)
            string.(MLJ.predict(mach, X_test_norm))
        end
        for idx in particiones
    ]...)

    # votacion por mayoria (si los 3 votos son distintos, gana el primero)
    y_pred = [StatsBase.mode(fila) for fila in eachrow(votos)]

    metrics = classification_metrics(y_test, y_pred)

    return DataFrame(
        model = [model_name],
        fold = [1],
        validation_batch = [first(unique(test_df.batch))],
        accuracy = [metrics.accuracy],
        macro_f1 = [metrics.macro_f1]
    )
end


# Stacking: base SVM + KNN + MLP, clasificador final MLP.

stacking = Stack(;
    metalearner = crear_mlp((50,)),
    resampling  = CV(nfolds=3),
    svm = ProbabilisticSVC(cost=0.5),
    knn = KNNClassifier(K=10),
    mlp = crear_mlp((50,))
)

modelos_compuestos = [
    ("Random Forest (500 arboles, prof. 10)",
        RandomForestClassifier(n_trees=500, max_depth=10, rng=104)),
    ("Stacking SVM+KNN+MLP -> MLP", stacking),
    ("XGBoost (por defecto)",  XGBoostClassifier()),
    ("LightGBM (por defecto)", LGBMClassifier())
    
]



resultados_compuestos = vcat([
    begin
        println("Evaluando en test: $nombre")
        evaluate_pipeline(MinMaxNode() |> modelo, fold_final, feature_cols; model_name=nombre)
    end
    for (nombre, modelo) in modelos_compuestos
]...)



#=
# CatBoost se entrena sin Min-Max: los arboles no dependen de la escala
# y asi se evitan problemas de PythonCall dentro de la pipeline
println("Evaluando en test: CatBoost (por defecto)")
resultados_catboost = evaluate_pipeline(
    CatBoostClassifier(),
    fold_final,
    feature_cols;
    model_name="CatBoost (por defecto)"
)
resultados_compuestos = vcat(resultados_compuestos, resultados_catboost)


=#
println("Evaluando en test: Hard Voting")
resultados_voting = evaluate_hard_voting(
    SVMClassifier(cost=0.5),
    train_data,
    test_data,
    feature_cols;
    model_name="Hard Voting 3 x SVM C=0.5"
)

resultados_compuestos = vcat(resultados_compuestos, resultados_voting)


# Tabla final: mejores de cada tipo + modelos compuestos
tabla_test = vcat(
    select(resultados_test, :model, :accuracy, :macro_f1),
    select(resultados_compuestos, :model, :accuracy, :macro_f1)
)
sort!(tabla_test, :macro_f1, rev=true)

println("\n========== RESULTADOS FINALES EN TEST ==========")
show(stdout, tabla_test; allrows=true, allcols=true, truncate=0)
println()


# ==============================================================================
# 5. VISUALIZACION DE LOS DATOS
# ==============================================================================

Pkg.add(["Plots", "ManifoldLearning"])
using Plots
import ManifoldLearning

# carpeta donde se guardan las figuras
mkpath("figuras")




# cogemos 2000 instancias de entrenamiento y 1000 de test al azar
Random.seed!(104)
idx_train_vis = shuffle(1:nrow(train_data))[1:2000]
idx_test_vis = shuffle(1:nrow(test_data))[1:1000]

train_vis = train_data[idx_train_vis, :]
test_vis = test_data[idx_test_vis, :]

X_train_vis, y_train_vis = prepare_xy(train_vis, feature_cols)
X_test_vis, y_test_vis = prepare_xy(test_vis, feature_cols)

# normalizamos con los minimos y maximos del entrenamiento
minmax_vis = MLJ.machine(MinMaxNode(), X_train_vis)
MLJ.fit!(minmax_vis, verbosity=0)

X_train_vis = MLJ.transform(minmax_vis, X_train_vis)
X_test_vis = MLJ.transform(minmax_vis, X_test_vis)


X_train_matriz = MLJ.matrix(X_train_vis)
X_test_matriz = MLJ.matrix(X_test_vis)




# dibuja la proyeccion de entrenamiento y la de test una al lado de la otra
function dibujar_proyeccion(nombre, train_2d, test_2d, y_train, y_test)

    grafico_train = scatter(train_2d[:, 1], train_2d[:, 2],
        group=string.(y_train), markersize=2,
        title=nombre * " - entrenamiento")

    grafico_test = scatter(test_2d[:, 1], test_2d[:, 2],
        group=string.(y_test), markersize=2,
        title=nombre * " - test", legend=false)

    grafico = plot(grafico_train, grafico_test, layout=(1, 2), size=(1200, 450))

    savefig(grafico, "figuras/proyeccion_" * nombre * ".png")
    display(grafico)
end


# t-SNE y LLE (en ManifoldLearning) no pueden proyectar datos nuevos (Isomap si). ARREGLO ISOMAP
# Para cada punto de test buscamos sus k vecinos mas cercanos de entrenamiento
# y lo colocamos en la media de sus posiciones en 2D
function proyectar_test_por_vecinos(X_train, train_2d, X_test; k=10)

    n_train = size(X_train, 1)
    n_test = size(X_test, 1)
    test_2d = zeros(n_test, 2)

    for i in 1:n_test

        # distancia euclidea del punto de test a cada punto de entrenamiento
        distancias = zeros(n_train)
        for j in 1:n_train
            distancias[j] = sqrt(sum((X_train[j, :] .- X_test[i, :]) .^ 2))
        end

        # los k vecinos mas cercanos
        vecinos = sortperm(distancias)[1:k]

        # posicion media de los vecinos
        test_2d[i, 1] = mean(train_2d[vecinos, 1])
        test_2d[i, 2] = mean(train_2d[vecinos, 2])
    end

    return test_2d
end


#  PCA

pca_mach = MLJ.machine(PCA(maxoutdim=2), X_train_vis)
MLJ.fit!(pca_mach, verbosity=0)

pca_train = MLJ.matrix(MLJ.transform(pca_mach, X_train_vis))
pca_test = MLJ.matrix(MLJ.transform(pca_mach, X_test_vis))

dibujar_proyeccion("PCA", pca_train, pca_test, y_train_vis, y_test_vis)


#  LDA

lda_mach = MLJ.machine(LDA(outdim=2, regcoef=1e-6), X_train_vis, y_train_vis)
MLJ.fit!(lda_mach, verbosity=0)

lda_train = MLJ.matrix(MLJ.transform(lda_mach, X_train_vis))
lda_test = MLJ.matrix(MLJ.transform(lda_mach, X_test_vis))

dibujar_proyeccion("LDA", lda_train, lda_test, y_train_vis, y_test_vis)


#  ICA

ica_modelo = ICA(outdim=2, alg=:fastica, fun=:gaus, maxiter=5000, tol=1e-2)
ica_mach = MLJ.machine(ica_modelo, X_train_vis)
MLJ.fit!(ica_mach, verbosity=0)

ica_train = MLJ.matrix(MLJ.transform(ica_mach, X_train_vis))
ica_test = MLJ.matrix(MLJ.transform(ica_mach, X_test_vis))

dibujar_proyeccion("ICA", ica_train, ica_test, y_train_vis, y_test_vis)


#  t-SNE

# ManifoldLearning trabaja con las instancias en columnas, por eso trasponemos
println("Calculando t-SNE...")
Random.seed!(104)
tsne_modelo = ManifoldLearning.fit(ManifoldLearning.TSNE, Matrix(X_train_matriz'); maxoutdim=2)

tsne_train = Matrix(ManifoldLearning.predict(tsne_modelo)')
tsne_test = proyectar_test_por_vecinos(X_train_matriz, tsne_train, X_test_matriz)

dibujar_proyeccion("t-SNE", tsne_train, tsne_test, y_train_vis, y_test_vis)


## 5.7 Datos para Isomap y LLE sin filas repetidas

# Isomap y LLE fallan con puntos repetidos (distancia 0 entre ellos),
# asi que quitamos las filas duplicadas de la muestra de entrenamiento
filas_unicas = unique(i -> round.(X_train_matriz[i, :], digits=6), 1:size(X_train_matriz, 1))

X_manifold = X_train_matriz[filas_unicas, :]
y_manifold = y_train_vis[filas_unicas]

println("Instancias de entrenamiento sin duplicados: ", length(filas_unicas))


## 5.8 Isomap

# ARREGLO ISOMAP
# ManifoldLearning v0.9.0 tiene un fallo en fit(Isomap) cuando el grafo de
# k vecinos tiene mas de una componente conexa: se queda con la componente
# mayor (renumerando sus vertices como 1..n), pero calcula las distancias
# geodesicas leyendo la matriz de pesos ORIGINAL con la numeracion nueva.
# Casi todas las aristas pasan a pesar 0, todas las geodesicas valen 0 y la
# proyeccion colapsa en el punto (0, 0).
# Solucion: volver a ajustar Isomap solo con los puntos de la componente mayor,
# de forma que la libreria reciba siempre un grafo conexo y no entre en esa rama.

function ajustar_isomap_conexo(X; k=12, maxoutdim=2)

    puntos = collect(1:size(X, 1))
    modelo = ManifoldLearning.fit(ManifoldLearning.Isomap, Matrix(X');
        k=k, maxoutdim=maxoutdim)

    # si se ha descartado algun punto, reajustamos sin ellos
    while length(ManifoldLearning.vertices(modelo)) < length(puntos)
        puntos = puntos[ManifoldLearning.vertices(modelo)]
        modelo = ManifoldLearning.fit(ManifoldLearning.Isomap, Matrix(X[puntos, :]');
            k=k, maxoutdim=maxoutdim)
    end

    return modelo, puntos
end

println("Calculando Isomap...")
isomap_modelo, puntos_isomap = ajustar_isomap_conexo(X_manifold; k=12, maxoutdim=2)
isomap_train = Matrix(ManifoldLearning.predict(isomap_modelo)')

println("Puntos proyectados por Isomap: ", length(puntos_isomap))

# comprobacion: no basta con que no haya NaN o infinitos,
# la proyeccion tampoco puede estar colapsada en un unico punto
println("Valores no validos en Isomap: ", count(x -> !isfinite(x), isomap_train))
rango_isomap = vec(maximum(isomap_train, dims=1) .- minimum(isomap_train, dims=1))
println("Rango de la proyeccion Isomap: ", rango_isomap)
@assert all(rango_isomap .> 1e-8) "La proyeccion Isomap esta colapsada"

# puntos aislados que Isomap deja fuera del grafo de vecinos
excluidos_isomap = setdiff(1:size(X_manifold, 1), puntos_isomap)
println("Puntos excluidos por Isomap: ", length(excluidos_isomap))
println("  gases: ", countmap(string.(y_manifold[excluidos_isomap])))
println("  batches: ", countmap(train_vis.batch[filas_unicas][excluidos_isomap]))

# A diferencia de t-SNE y LLE, Isomap si permite proyectar datos nuevos:
# la geodesica de cada punto de test se obtiene a traves de sus k vecinos de
# entrenamiento y se proyecta con los autovectores aprendidos en entrenamiento
isomap_test = Matrix(ManifoldLearning.predict(isomap_modelo, Matrix(X_test_matriz'))')

dibujar_proyeccion("Isomap", isomap_train, isomap_test, y_manifold[puntos_isomap], y_test_vis)


## 5.9 LLE

println("Calculando LLE...")
lle_modelo = ManifoldLearning.fit(ManifoldLearning.LLE, Matrix(X_manifold'); maxoutdim=2)
lle_train = Matrix(ManifoldLearning.predict(lle_modelo)')

println("Valores no validos en LLE: ", count(x -> !isfinite(x), lle_train))

puntos_lle = ManifoldLearning.vertices(lle_modelo)
println("Puntos proyectados por LLE: ", length(puntos_lle))

lle_test = proyectar_test_por_vecinos(X_manifold[puntos_lle, :], lle_train, X_test_matriz)

dibujar_proyeccion("LLE", lle_train, lle_test, y_manifold[puntos_lle], y_test_vis)