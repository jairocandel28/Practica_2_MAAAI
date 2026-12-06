
# ==============================================================================
# 0. PAQUETES
# ==============================================================================
# Se instalan solo los paquetes que falten, para no recalcular las
# dependencias en cada ejecucion

using Pkg

paquetes_necesarios = [
    "DataFrames", "StatsBase", "CategoricalArrays", "Tables", "HypothesisTests",
    "Distributions", "MLJ", "MLJBase", "MLJModelInterface", "MLJLinearModels",
    "MLJFlux", "Flux", "Optimisers", "MultivariateStats",
    "MLJMultivariateStatsInterface", "NearestNeighborModels",
    "LIBSVM", "MLJLIBSVMInterface", "DecisionTree", "MLJDecisionTreeInterface",
    "EvoTrees", "XGBoost", "MLJXGBoostInterface", "LightGBM", "CatBoost",
    "CondaPkg", "Plots", "ManifoldLearning"
]

paquetes_instalados = keys(Pkg.project().dependencies)
paquetes_que_faltan = filter(p -> !(p in paquetes_instalados), paquetes_necesarios)

if !isempty(paquetes_que_faltan)
    println("Instalando paquetes: ", paquetes_que_faltan)
    Pkg.add(paquetes_que_faltan)
end

using Pkg
using DataFrames
using Pkg
using Pkg
using CategoricalArrays
using Pkg
using Statistics
using Random
using Pkg
using MLJ
import MLJModelInterface
import MLJBase
using MLJFlux
import Flux
import Optimisers
Random.seed!(104)
# SVM de LIBSVM 
using LIBSVM, MLJLIBSVMInterface
using StatsBase
SVMClassifier = MLJ.@load SVC pkg=LIBSVM verbosity=0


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

        if MLJ.prediction_type(mach.model) == :probabilistic
            predictions = MLJ.predict_mode(mach, X_valid_fold)
        else
            predictions = MLJ.predict(mach, X_valid_fold)
        end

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

using CondaPkg
CondaPkg.add("pandas"; version="<3")
using StatsBase

RandomForestClassifier = MLJ.@load RandomForestClassifier pkg=DecisionTree verbosity=0
XGBoostClassifier      = MLJ.@load XGBoostClassifier pkg=XGBoost verbosity=0
LGBMClassifier         = MLJ.@load LGBMClassifier pkg=LightGBM verbosity=0
CatBoostClassifier     = MLJ.@load CatBoostClassifier pkg=CatBoost verbosity=0
ProbabilisticSVC       = MLJ.@load ProbabilisticSVC pkg=LIBSVM verbosity=0


# Hard Voting como nodo de MLJ: el entrenamiento se divide en n particiones
# estratificadas por gas (semilla 104), se entrena una copia del modelo base en
# cada una y la prediccion es el voto mayoritario (si todos los votos son
# distintos, gana el del primer modelo). El modelo base debe ser determinista (SVM).
mutable struct HardVotingNode <: MLJModelInterface.Deterministic
    modelo_base
    n_particiones::Int
    semilla::Int
end

HardVotingNode(; modelo_base=SVMClassifier(cost=0.5), n_particiones=3, semilla=104) =
    HardVotingNode(modelo_base, n_particiones, semilla)

MLJModelInterface.input_scitype(::Type{<:HardVotingNode}) =
    MLJModelInterface.Table(MLJModelInterface.Continuous)

MLJModelInterface.target_scitype(::Type{<:HardVotingNode}) =
    AbstractVector{<:MLJModelInterface.Finite}

function MLJModelInterface.fit(modelo::HardVotingNode, verbosity::Int, X, y)

    # particiones estratificadas por gas
    fracciones = fill(1 / modelo.n_particiones, modelo.n_particiones - 1)
    particiones = MLJ.partition(1:length(y), fracciones...;
        shuffle=true, rng=modelo.semilla, stratify=y)

    # una copia del modelo base entrenada con cada particion
    maquinas = []
    for indices in particiones
        mach = MLJ.machine(deepcopy(modelo.modelo_base), MLJ.selectrows(X, indices), y[indices])
        MLJ.fit!(mach, verbosity=0)
        push!(maquinas, mach)
    end

    return (maquinas, levels(y)), nothing, NamedTuple()
end

function MLJModelInterface.predict(modelo::HardVotingNode, fitresult, Xnew)

    maquinas, clases = fitresult

    # una columna de votos por cada modelo
    votos = hcat([string.(MLJ.predict(mach, Xnew)) for mach in maquinas]...)

    # voto mayoritario de cada instancia
    ganadores = [StatsBase.mode(fila) for fila in eachrow(votos)]

    return categorical(ganadores, levels=clases)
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




# CatBoost: se entrena sin Min-Max (los arboles no dependen de la escala).
# Sus predicciones llegan como una lista de Python y las pasamos a texto
println("Evaluando en test: CatBoost (por defecto)")

X_train_cb, y_train_cb = prepare_xy(train_data, feature_cols)
X_test_cb, y_test_cb = prepare_xy(test_data, feature_cols)

catboost_mach = MLJ.machine(CatBoostClassifier(), X_train_cb, y_train_cb)
MLJ.fit!(catboost_mach, verbosity=0)

predicciones_cb = [string(p) for p in MLJ.predict_mode(catboost_mach, X_test_cb)]
metricas_cb = classification_metrics(y_test_cb, predicciones_cb)

resultados_catboost = DataFrame(
    model = ["CatBoost (por defecto)"],
    fold = [1],
    validation_batch = [first(unique(test_data.batch))],
    accuracy = [metricas_cb.accuracy],
    macro_f1 = [metricas_cb.macro_f1]
)

resultados_compuestos = vcat(resultados_compuestos, resultados_catboost)


println("Evaluando en test: Hard Voting")

hard_voting = HardVotingNode(modelo_base=SVMClassifier(cost=0.5), n_particiones=3, semilla=104)

resultados_voting = evaluate_pipeline(
    MinMaxNode() |> hard_voting,
    fold_final,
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


using Plots
import ManifoldLearning

# carpeta donde se guardan las figuras
cd(@__DIR__)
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


# t-SNE y LLE 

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


# Datos para Isomap y LLE sin filas repetidas

filas_unicas = unique(i -> round.(X_train_matriz[i, :], digits=6), 1:size(X_train_matriz, 1))

X_manifold = X_train_matriz[filas_unicas, :]
y_manifold = y_train_vis[filas_unicas]

println("Instancias de entrenamiento sin duplicados: ", length(filas_unicas))


## 5.8 Isomap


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

println("Valores no validos en Isomap: ", count(x -> !isfinite(x), isomap_train))
rango_isomap = vec(maximum(isomap_train, dims=1) .- minimum(isomap_train, dims=1))
println("Rango de la proyeccion Isomap: ", rango_isomap)
@assert all(rango_isomap .> 1e-8) "La proyeccion Isomap esta colapsada"

excluidos_isomap = setdiff(1:size(X_manifold, 1), puntos_isomap)
println("Puntos excluidos por Isomap: ", length(excluidos_isomap))
println("  gases: ", countmap(string.(y_manifold[excluidos_isomap])))
println("  batches: ", countmap(train_vis.batch[filas_unicas][excluidos_isomap]))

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

# ==============================================================================
# 6. SIGNIFICACION DE LAS VARIABLES (Random Forest y XGBoost)
# ==============================================================================
#
# Todo este apartado usa UNICAMENTE los batches de entrenamiento (1-9).
# El batch de test (10) no se usa ni para calcular importancias ni para medir
# la deriva, para no introducir informacion del test en ningun analisis.
#
# No se aplica Min-Max: los arboles son invariantes a transformaciones
# monotonas de cada variable y aqui no se evalua sobre datos nuevos, asi que
# las importancias serian exactamente las mismas con o sin normalizar.


## 6.1 Nombres descriptivos de las variables

tipos_caracteristica = ["DR", "|DR|", "EMAi0.001", "EMAi0.01", "EMAi0.1",
                        "EMAd0.001", "EMAd0.01", "EMAd0.1"]

sensor_de_variable(j) = (j - 1) ÷ 8 + 1
tipo_de_variable(j) = (j - 1) % 8 + 1

nombres_variables = [
    "S" * lpad(sensor_de_variable(j), 2, '0') * "_" * tipos_caracteristica[tipo_de_variable(j)]
    for j in eachindex(feature_cols)]

etiquetas_sensores = ["S" * lpad(s, 2, '0') for s in 1:16]


## 6.2 Funciones auxiliares

crear_rf_importancia() = RandomForestClassifier(n_trees=500, max_depth=10, rng=104)

crear_xgb_importancia() = XGBoostClassifier(importance_type="total_gain", seed=104)

function calcular_importancias(modelo, df, feature_cols)

    X, y = prepare_xy(df, feature_cols)

    mach = MLJ.machine(modelo, X, y)
    MLJ.fit!(mach, verbosity=0)

    pares = MLJBase.feature_importances(mach)
    pares === nothing && error("El modelo no proporciona importancias de variables")

    diccionario = Dict(Symbol(k) => Float64(v) for (k, v) in pares)
    valores = [get(diccionario, col, 0.0) for col in feature_cols]

    total = sum(valores)
    return total > 0 ? valores ./ total : valores
end


ranking_importancia(v) = invperm(sortperm(v, rev=true))

importancia_por_sensor(v) = [sum(v[sensor_de_variable.(eachindex(v)) .== s]) for s in 1:16]
importancia_por_tipo(v) = [sum(v[tipo_de_variable.(eachindex(v)) .== t]) for t in 1:8]

solapamiento_top(a, b, k) =
    length(intersect(sortperm(a, rev=true)[1:k], sortperm(b, rev=true)[1:k])) / k


## 6.3 Importancia global (entrenamiento con los batches 1-9)

println("\n========== IMPORTANCIA DE VARIABLES (BATCHES 1-9) ==========")

println("Entrenando Random Forest...")
importancia_rf = calcular_importancias(crear_rf_importancia(), train_data, feature_cols)

println("Entrenando XGBoost...")
importancia_xgb = calcular_importancias(crear_xgb_importancia(), train_data, feature_cols)

importancia_media = (importancia_rf .+ importancia_xgb) ./ 2
orden_importancia = sortperm(importancia_media, rev=true)

rho_rf_xgb = corspearman(importancia_rf, importancia_xgb)

println("Correlacion de Spearman entre los rankings de RF y XGBoost: ", round(rho_rf_xgb, digits=3))
println("Variables comunes en el top-10: ", round(Int, 100 * solapamiento_top(importancia_rf, importancia_xgb, 10)), "%")
println("Variables comunes en el top-20: ", round(Int, 100 * solapamiento_top(importancia_rf, importancia_xgb, 20)), "%")
println("Variables con importancia 0 en XGBoost: ", count(iszero, importancia_xgb))


## 6.4 Puntuacion de deriva de cada variable

function eta_cuadrado(valores, grupos)
    media = mean(valores)
    sst = sum((valores .- media) .^ 2)
    sst == 0 && return 0.0
    ssb = sum(count(==(g), grupos) * (mean(valores[grupos .== g]) - media)^2
              for g in unique(grupos))
    return ssb / sst
end

function residuos_concentracion(x, concentracion)
    A = hcat(ones(length(x)), log.(concentracion))
    return x .- A * (A \ x)
end

function puntuacion_deriva(df, feature_cols)
    gases = sort(unique(df.gas))

    return map(feature_cols) do col
        etas = Float64[]
        for g in gases
            filas = df.gas .== g
            length(unique(df.batch[filas])) < 2 && continue
            r = residuos_concentracion(Float64.(df[filas, col]), df.concentration_ppmv[filas])
            push!(etas, eta_cuadrado(r, df.batch[filas]))
        end
        isempty(etas) ? 0.0 : mean(etas)
    end
end

deriva_variables = puntuacion_deriva(train_data, feature_cols)


## 6.5 Tablas de importancia

tabla_importancia = DataFrame(
    variable = nombres_variables,
    columna = String.(feature_cols),
    importancia_rf = importancia_rf,
    ranking_rf = ranking_importancia(importancia_rf),
    importancia_xgb = importancia_xgb,
    ranking_xgb = ranking_importancia(importancia_xgb),
    importancia_media = importancia_media,
    deriva = deriva_variables
)
sort!(tabla_importancia, :importancia_media, rev=true)

println("\nTop 20 variables (media de RF y XGBoost):")
show(stdout, first(tabla_importancia, 20); allrows=true, allcols=true, truncate=0)
println()

tabla_sensores = DataFrame(
    sensor = etiquetas_sensores,
    importancia_rf = importancia_por_sensor(importancia_rf),
    importancia_xgb = importancia_por_sensor(importancia_xgb),
    deriva_media = [mean(deriva_variables[sensor_de_variable.(eachindex(feature_cols)) .== s]) for s in 1:16]
)

println("\nImportancia y deriva por sensor:")
show(stdout, sort(tabla_sensores, :importancia_rf, rev=true); allrows=true, allcols=true, truncate=0)
println()

tabla_tipos = DataFrame(
    tipo = tipos_caracteristica,
    importancia_rf = importancia_por_tipo(importancia_rf),
    importancia_xgb = importancia_por_tipo(importancia_xgb),
    deriva_media = [mean(deriva_variables[tipo_de_variable.(eachindex(feature_cols)) .== t]) for t in 1:8]
)

println("\nImportancia y deriva por tipo de caracteristica:")
show(stdout, sort(tabla_tipos, :importancia_rf, rev=true); allrows=true, allcols=true, truncate=0)
println()

println("\nConcordancia RF-XGBoost por sensor (rho de Spearman): ",
    round(corspearman(tabla_sensores.importancia_rf, tabla_sensores.importancia_xgb), digits=3))
println("Concordancia RF-XGBoost por tipo de caracteristica (rho de Spearman): ",
    round(corspearman(tabla_tipos.importancia_rf, tabla_tipos.importancia_xgb), digits=3))

top3_sensores = sortperm(tabla_sensores.importancia_rf .+ tabla_sensores.importancia_xgb, rev=true)[1:3]
println("Importancia acumulada de los 3 sensores principales (",
    join(etiquetas_sensores[top3_sensores], ", "), "): RF = ",
    round(sum(tabla_sensores.importancia_rf[top3_sensores]), digits=3), " | XGBoost = ",
    round(sum(tabla_sensores.importancia_xgb[top3_sensores]), digits=3))


## 6.6 Graficos de importancia global

function grafico_top_importancia(importancias, titulo, color; k=20)
    orden = sortperm(importancias, rev=true)[1:k]
    return bar(1:k, importancias[orden];
        xticks=(1:k, nombres_variables[orden]), xrotation=60, xtickfontsize=7,
        color=color, legend=false, title=titulo, ylabel="importancia normalizada")
end

function barras_agrupadas(a, b, etiquetas, titulo)
    x = 1:length(a)
    p = bar(x .- 0.2, a; bar_width=0.4, label="Random Forest", title=titulo,
        xticks=(x, etiquetas), xrotation=45, ylabel="importancia acumulada")
    bar!(p, x .+ 0.2, b; bar_width=0.4, label="XGBoost")
    return p
end

grafico_importancia_global = plot(
    grafico_top_importancia(importancia_rf, "Random Forest (reduccion de impureza): top 20",
        palette(:default)[1]),
    grafico_top_importancia(importancia_xgb, "XGBoost (total gain): top 20",
        palette(:default)[2]),
    layout=(2, 1), size=(1100, 900), left_margin=8Plots.mm, bottom_margin=12Plots.mm)

savefig(grafico_importancia_global, "figuras/importancia_top20.png")
display(grafico_importancia_global)

grafico_sensor_tipo = plot(
    barras_agrupadas(tabla_sensores.importancia_rf, tabla_sensores.importancia_xgb,
        etiquetas_sensores, "Importancia por sensor"),
    barras_agrupadas(tabla_tipos.importancia_rf, tabla_tipos.importancia_xgb,
        tipos_caracteristica, "Importancia por tipo de caracteristica"),
    layout=(1, 2), size=(1400, 450), left_margin=5Plots.mm, bottom_margin=10Plots.mm)

savefig(grafico_sensor_tipo, "figuras/importancia_sensor_tipo.png")
display(grafico_sensor_tipo)


## 6.7 Estabilidad de la importancia entre batches

# se entrena un modelo independiente con cada batch de entrenamiento
batches_importancia = sort(unique(train_data.batch))

function importancias_por_batch(crear_modelo, df, feature_cols, batches)
    return hcat([calcular_importancias(crear_modelo(), df[df.batch .== b, :], feature_cols)
                 for b in batches]...)
end

println("\nCalculando importancias por batch (Random Forest)...")
importancia_batches_rf = importancias_por_batch(crear_rf_importancia, train_data, feature_cols, batches_importancia)

println("Calculando importancias por batch (XGBoost)...")
importancia_batches_xgb = importancias_por_batch(crear_xgb_importancia, train_data, feature_cols, batches_importancia)

correlacion_entre_batches(M) =
    [corspearman(M[:, i], M[:, j]) for i in axes(M, 2), j in axes(M, 2)]


solapamiento_entre_batches(M, k) =
    [solapamiento_top(M[:, i], M[:, j], k) for i in axes(M, 2), j in axes(M, 2)]


correlacion_por_distancia(C) =
    [mean(C[i, i + d] for i in 1:(size(C, 1) - d)) for d in 1:(size(C, 1) - 1)]

function frecuencia_top(M, k)
    conteo = zeros(Int, size(M, 1))
    for b in axes(M, 2)
        conteo[sortperm(M[:, b], rev=true)[1:k]] .+= 1
    end
    return conteo
end

correlacion_batches_rf = correlacion_entre_batches(importancia_batches_rf)
correlacion_batches_xgb = correlacion_entre_batches(importancia_batches_xgb)

distancia_rf = correlacion_por_distancia(correlacion_batches_rf)
distancia_xgb = correlacion_por_distancia(correlacion_batches_xgb)

top10_distancia_rf = correlacion_por_distancia(solapamiento_entre_batches(importancia_batches_rf, 10))
top10_distancia_xgb = correlacion_por_distancia(solapamiento_entre_batches(importancia_batches_xgb, 10))

println("\nSimilitud media de las importancias segun la distancia entre batches:")
show(stdout, DataFrame(
        distancia = 1:length(distancia_rf),
        pares = length(batches_importancia) .- (1:length(distancia_rf)),
        rho_rf = distancia_rf,
        rho_xgb = distancia_xgb,
        top10_comun_rf = top10_distancia_rf,
        top10_comun_xgb = top10_distancia_xgb);
    allrows=true, allcols=true, truncate=0)
println()

println("\nCorrelacion de cada batch con la importancia global:")
show(stdout, DataFrame(
        batch = batches_importancia,
        instancias = [count(==(b), train_data.batch) for b in batches_importancia],
        rho_rf = [corspearman(importancia_batches_rf[:, i], importancia_rf) for i in eachindex(batches_importancia)],
        rho_xgb = [corspearman(importancia_batches_xgb[:, i], importancia_xgb) for i in eachindex(batches_importancia)]);
    allrows=true, allcols=true, truncate=0)
println()

tabla_estabilidad = DataFrame(
    variable = nombres_variables,
    top10_batches_rf = frecuencia_top(importancia_batches_rf, 10),
    top10_batches_xgb = frecuencia_top(importancia_batches_xgb, 10),
    importancia_media = importancia_media,
    deriva = deriva_variables
)
sort!(tabla_estabilidad, [:top10_batches_rf, :top10_batches_xgb], rev=true)

println("\nVariables que mas veces aparecen en el top-10 de cada batch (de ", length(batches_importancia), " batches):")
show(stdout, first(tabla_estabilidad, 15); allrows=true, allcols=true, truncate=0)
println()


## 6.8 Graficos de estabilidad

function heatmap_correlacion(C, batches, titulo)
    n = size(C, 1)
    anotaciones = [(j, i, Plots.text(string(round(C[i, j], digits=2)), 7,
                                     abs(C[i, j]) > 0.6 ? :white : :black))
                   for i in 1:n for j in 1:n]
    return heatmap(1:n, 1:n, C; c=:balance, clims=(-1, 1), yflip=true,
        xticks=(1:n, string.(batches)), yticks=(1:n, string.(batches)),
        xlabel="batch", ylabel="batch", title=titulo, annotations=anotaciones)
end

grafico_distancia = plot(1:length(distancia_rf), distancia_rf;
    marker=:circle, color=palette(:default)[1], label="RF (rho de Spearman)",
    xticks=1:length(distancia_rf), ylims=(0, 1),
    xlabel="distancia entre batches", ylabel="similitud media",
    title="Similitud de importancias vs distancia temporal")
plot!(grafico_distancia, 1:length(distancia_xgb), distancia_xgb;
    marker=:circle, color=palette(:default)[2], label="XGBoost (rho de Spearman)")
plot!(grafico_distancia, 1:length(top10_distancia_rf), top10_distancia_rf;
    marker=:square, linestyle=:dash, color=palette(:default)[1], label="RF (fraccion top-10 comun)")
plot!(grafico_distancia, 1:length(top10_distancia_xgb), top10_distancia_xgb;
    marker=:square, linestyle=:dash, color=palette(:default)[2], label="XGBoost (fraccion top-10 comun)")

grafico_estabilidad = plot(
    heatmap_correlacion(correlacion_batches_rf, batches_importancia, "RF: rho de Spearman entre batches"),
    heatmap_correlacion(correlacion_batches_xgb, batches_importancia, "XGBoost: rho de Spearman entre batches"),
    grafico_distancia,
    layout=(1, 3), size=(1800, 520), left_margin=5Plots.mm, bottom_margin=6Plots.mm)

savefig(grafico_estabilidad, "figuras/estabilidad_importancia_batches.png")
display(grafico_estabilidad)

# importancia acumulada por sensor en cada batch (matriz 16 x numero de batches)
sensores_por_batch(M) = hcat([importancia_por_sensor(M[:, b]) for b in axes(M, 2)]...)

function heatmap_sensores(M, batches, titulo)
    return heatmap(1:length(batches), 1:16, sensores_por_batch(M); c=:viridis, yflip=true,
        xticks=(1:length(batches), string.(batches)), yticks=(1:16, etiquetas_sensores),
        xlabel="batch", title=titulo)
end

grafico_sensores_batches = plot(
    heatmap_sensores(importancia_batches_rf, batches_importancia, "RF: importancia por sensor y batch"),
    heatmap_sensores(importancia_batches_xgb, batches_importancia, "XGBoost: importancia por sensor y batch"),
    layout=(1, 2), size=(1300, 550), left_margin=5Plots.mm, bottom_margin=5Plots.mm)

savefig(grafico_sensores_batches, "figuras/importancia_sensor_batch.png")
display(grafico_sensores_batches)


## 6.9 Relacion entre importancia y deriva

top20_importancia = orden_importancia[1:20]
rho_importancia_deriva = corspearman(importancia_media, deriva_variables)

println("\n========== IMPORTANCIA FRENTE A DERIVA ==========")
println("Correlacion de Spearman importancia-deriva (128 variables): ", round(rho_importancia_deriva, digits=3))
println("Deriva media del top-20: ", round(mean(deriva_variables[top20_importancia]), digits=3),
    " | deriva media de todas las variables: ", round(mean(deriva_variables), digits=3))
println("Deriva minima: ", nombres_variables[argmin(deriva_variables)], " = ",
    round(minimum(deriva_variables), digits=3), " | deriva maxima: ",
    nombres_variables[argmax(deriva_variables)], " = ", round(maximum(deriva_variables), digits=3))

# dentro del top-20, variables mas y menos afectadas por la deriva
top20_por_deriva = top20_importancia[sortperm(deriva_variables[top20_importancia])]
println("Top-20 con MENOS deriva: ", join(nombres_variables[top20_por_deriva[1:5]], ", "))
println("Top-20 con MAS deriva:   ", join(nombres_variables[reverse(top20_por_deriva)[1:5]], ", "))

# se etiquetan las 10 variables mas importantes
etiquetas_dispersion = fill("", length(feature_cols))
etiquetas_dispersion[orden_importancia[1:10]] .= nombres_variables[orden_importancia[1:10]]

grafico_importancia_deriva = scatter(importancia_media, deriva_variables;
    series_annotations=Plots.text.(etiquetas_dispersion, 6, :left),
    markersize=3, legend=false, size=(950, 600), left_margin=5Plots.mm,
    xlims=(0, 1.2 * maximum(importancia_media)),
    xlabel="importancia media (RF + XGBoost)",
    ylabel="deriva (eta^2 del batch por gas, sin efecto de concentracion)",
    title="Importancia frente a deriva temporal (batches 1-9)")
hline!(grafico_importancia_deriva, [median(deriva_variables)]; linestyle=:dash, color=:gray)
vline!(grafico_importancia_deriva, [importancia_media[orden_importancia[20]]]; linestyle=:dash, color=:gray)

savefig(grafico_importancia_deriva, "figuras/importancia_vs_deriva.png")
display(grafico_importancia_deriva)


# evolucion por batch de una variable
function medianas_ajustadas_por_batch(df, col, batches)
    gases = sort(unique(df.gas))
    M = fill(NaN, length(batches), length(gases))

    for (jg, g) in enumerate(gases)
        filas = df.gas .== g
        x = Float64.(df[filas, col])
        lc = log.(df.concentration_ppmv[filas])
        coeficientes = hcat(ones(length(x)), lc) \ x
        x_ajustado = x .- coeficientes[2] .* (lc .- mean(lc))
        batches_gas = df.batch[filas]

        for (ib, b) in enumerate(batches)
            if any(==(b), batches_gas)
                M[ib, jg] = median(x_ajustado[batches_gas .== b])
            end
        end
    end

    return M, gases
end

function grafico_evolucion_variable(j, subtitulo)
    M, gases = medianas_ajustadas_por_batch(train_data, feature_cols[j], batches_importancia)
    return plot(batches_importancia, M; label=permutedims(gases), marker=:circle,
        xticks=batches_importancia, xlabel="batch", ylabel="mediana ajustada",
        title=nombres_variables[j] * " (" * subtitulo * ", deriva = " *
              string(round(deriva_variables[j], digits=2)) * ")",
        titlefontsize=10, legend=:outertopright)
end

grafico_evolucion = plot(
    grafico_evolucion_variable(reverse(top20_por_deriva)[1], "top-20 con mas deriva"),
    grafico_evolucion_variable(top20_por_deriva[1], "top-20 con menos deriva"),
    layout=(1, 2), size=(1500, 480), left_margin=6Plots.mm, bottom_margin=6Plots.mm)

savefig(grafico_evolucion, "figuras/evolucion_variables_batches.png")
display(grafico_evolucion)


## 6.10 Resumen para la memoria

println("\n========== RESUMEN SIGNIFICACION DE VARIABLES ==========")
println("Top-5 RF:      ", join(nombres_variables[sortperm(importancia_rf, rev=true)[1:5]], ", "))
println("Top-5 XGBoost: ", join(nombres_variables[sortperm(importancia_xgb, rev=true)[1:5]], ", "))
println("Sensor mas importante (RF / XGBoost): ",
    etiquetas_sensores[argmax(tabla_sensores.importancia_rf)], " / ",
    etiquetas_sensores[argmax(tabla_sensores.importancia_xgb)])
println("Tipo mas importante (RF / XGBoost): ",
    tipos_caracteristica[argmax(tabla_tipos.importancia_rf)], " / ",
    tipos_caracteristica[argmax(tabla_tipos.importancia_xgb)])
println("rho RF-XGBoost (global): ", round(rho_rf_xgb, digits=3))
println("rho medio entre batches consecutivos (RF / XGBoost): ",
    round(distancia_rf[1], digits=3), " / ", round(distancia_xgb[1], digits=3))
println("rho medio entre los batches mas alejados (RF / XGBoost): ",
    round(distancia_rf[end], digits=3), " / ", round(distancia_xgb[end], digits=3),
    "  (un solo par: batch 1 frente a batch 9)")
println("top-10 comun entre batches consecutivos (RF / XGBoost): ",
    round(top10_distancia_rf[1], digits=3), " / ", round(top10_distancia_xgb[1], digits=3))
println("top-10 comun entre los batches mas alejados (RF / XGBoost): ",
    round(top10_distancia_rf[end], digits=3), " / ", round(top10_distancia_xgb[end], digits=3))
println("rho importancia-deriva: ", round(rho_importancia_deriva, digits=3))


# ==============================================================================
# 7. COMPARACION ESTADISTICA DE LOS MODELOS (validacion cruzada)
# ==============================================================================
#
# Para cada familia de modelos (KNN, SVM, MLP y ensembles) se comparan todas
# sus configuraciones con la macro-F1 de los 5 folds:
#   1. Test de Friedman: en cada fold se ordenan las configuraciones
#      (rango 1 = la mejor) y se comprueba si los rangos medios son distintos
#      de lo que se esperaria por azar.
#   2. Test de Nemenyi: dos configuraciones son distintas si sus rangos medios
#      se diferencian mas que la distancia critica (CD).
# No se usa Wilcoxon por parejas: con solo 5 folds su p-valor minimo es
# 0.0625, asi que nunca podria salir significativo al 5 %.

import Distributions


## 7.1 Funciones auxiliares

# agrupamos los tres tipos de ensemble en una sola familia
function familia_modelo(nombre)
    tipo = tipo_modelo(nombre)
    if tipo == "Bagging" || tipo == "AdaBoost" || tipo == "EvoTree"
        return "Ensembles"
    end
    return tipo
end

# valores criticos q (alfa = 0.05) del test de Nemenyi para k = 2..10 modelos
q_nemenyi = Dict(2 => 1.960, 3 => 2.343, 4 => 2.569, 5 => 2.728, 6 => 2.850,
                 7 => 2.949, 8 => 3.031, 9 => 3.102, 10 => 3.164)

function test_friedman(resultados)

    modelos = unique(resultados.model)
    lista_folds = sort(unique(resultados.fold))
    n = length(lista_folds)
    k = length(modelos)

    # matriz de macro-F1: una fila por fold y una columna por configuracion
    puntuaciones = zeros(n, k)
    for j in 1:k
        for i in 1:n
            fila = (resultados.model .== modelos[j]) .& (resultados.fold .== lista_folds[i])
            puntuaciones[i, j] = resultados.macro_f1[fila][1]
        end
    end

    # rangos dentro de cada fold (1 = mejor macro-F1; los empates reciben el rango medio)
    rangos = zeros(n, k)
    for i in 1:n
        rangos[i, :] = tiedrank(-puntuaciones[i, :])
    end
    rango_medio = vec(mean(rangos, dims=1))

    # estadistico de Friedman y su p-valor (chi-cuadrado con k-1 grados de libertad)
    chi2 = 12 * n / (k * (k + 1)) * sum(rango_medio .^ 2) - 3 * n * (k + 1)
    p_valor = Distributions.ccdf(Distributions.Chisq(k - 1), chi2)

    # distancia critica de Nemenyi
    distancia_critica = q_nemenyi[k] * sqrt(k * (k + 1) / (6 * n))

    tabla = DataFrame(
        model = modelos,
        macro_f1_media = vec(mean(puntuaciones, dims=1)),
        macro_f1_desviacion = vec(std(puntuaciones, dims=1)),
        rango_medio = rango_medio
    )
    sort!(tabla, :rango_medio)

    # configuraciones que no se pueden distinguir de la mejor
    tabla.igual_a_la_mejor = (tabla.rango_medio .- tabla.rango_medio[1]) .<= distancia_critica

    return (tabla=tabla, chi2=chi2, p_valor=p_valor,
            distancia_critica=distancia_critica, n=n, k=k)
end

# barras con la macro-F1 media y su desviacion, ordenadas por rango medio
# (en azul, las configuraciones que no se distinguen de la mejor)
function grafico_comparacion(familia, resultado)

    tabla = resultado.tabla

    colores = [tabla.igual_a_la_mejor[i] ? :steelblue : :lightgray for i in 1:nrow(tabla)]
    etiquetas = [tabla.model[i] * " (R = " * string(round(tabla.rango_medio[i], digits=1)) * ")"
                 for i in 1:nrow(tabla)]

    titulo = familia * ": Friedman p = " * string(round(resultado.p_valor, digits=3)) *
             ", CD Nemenyi = " * string(round(resultado.distancia_critica, digits=2))

    return bar(1:nrow(tabla), tabla.macro_f1_media;
        yerror=tabla.macro_f1_desviacion, color=colores, legend=false,
        xticks=(1:nrow(tabla), etiquetas), xrotation=30, xtickfontsize=7,
        ylims=(0, 1), ylabel="macro-F1 (media ± desv.)",
        title=titulo, titlefontsize=10,
        size=(1100, 550), bottom_margin=25Plots.mm, left_margin=5Plots.mm)
end


## 7.2 Comparacion de cada familia de modelos

resultados_cv_todos = vcat(resultados_knn, resultados_svm, resultados_mlp,
                           resultados_tecnicas, resultados_ensemble)
resultados_cv_todos.familia = familia_modelo.(resultados_cv_todos.model)

for familia in ["KNN", "SVM", "MLP", "Ensembles"]

    resultado = test_friedman(resultados_cv_todos[resultados_cv_todos.familia .== familia, :])

    println("\n========== COMPARACION ESTADISTICA: ", familia, " ==========")
    println("Configuraciones: ", resultado.k, " | folds: ", resultado.n)
    println("Friedman: chi2 = ", round(resultado.chi2, digits=3),
            " | p-valor = ", round(resultado.p_valor, digits=4))
    if resultado.p_valor < 0.05
        println("Hay diferencias significativas entre las configuraciones (alfa = 0.05)")
    else
        println("No hay diferencias significativas entre las configuraciones (alfa = 0.05)")
    end
    println("Distancia critica de Nemenyi: ", round(resultado.distancia_critica, digits=3))
    show(stdout, resultado.tabla; allrows=true, allcols=true, truncate=0)
    println()

    grafico = grafico_comparacion(familia, resultado)
    savefig(grafico, "figuras/comparacion_" * familia * ".png")
    display(grafico)
end


## 7.3 Validacion cruzada frente a test (mejor modelo de cada tipo)

posiciones = collect(1:nrow(comparacion))

grafico_cv_test = bar(posiciones .- 0.2, comparacion.macro_f1_cv;
    bar_width=0.4, label="Validación cruzada (media de 5 folds)",
    xticks=(posiciones, comparacion.model), xrotation=20, xtickfontsize=8,
    ylims=(0, 1), ylabel="macro-F1",
    title="Macro-F1 en validación cruzada y en test (batch 10)",
    size=(1100, 550), bottom_margin=15Plots.mm, left_margin=5Plots.mm)

bar!(grafico_cv_test, posiciones .+ 0.2, comparacion.macro_f1_test;
    bar_width=0.4, label="Test")

savefig(grafico_cv_test, "figuras/cv_frente_a_test.png")
display(grafico_cv_test)


# ==============================================================================
# 8. VALIDACION INCORRECTA (ALEATORIA) FRENTE A LA CORRECTA (POR BATCHES)
# ==============================================================================
## 8.1 Folds aleatorios

Random.seed!(104)
indices_mezclados = shuffle(1:nrow(train_data))
tamano_fold = ceil(Int, nrow(train_data) / 5)

folds_aleatorios = []

for i in 1:5
    inicio = (i - 1) * tamano_fold + 1
    fin = min(i * tamano_fold, nrow(train_data))

    indices_validacion = indices_mezclados[inicio:fin]
    indices_entrenamiento = setdiff(indices_mezclados, indices_validacion)

    push!(folds_aleatorios,
        (train = train_data[indices_entrenamiento, :],
         validation = train_data[indices_validacion, :]))
end


## 8.2 Comparacion

modelos_validacion = ["KNN k=10 sin filtro", "ANOVA + PCA + MLP [50]"]

tabla_validacion = DataFrame(
    model = String[],
    cv_por_batches = Float64[],
    cv_aleatoria = Float64[],
    test = Float64[]
)

for nombre in modelos_validacion

    println("Evaluando con validacion aleatoria: ", nombre)
    resultados_aleatorios = evaluadores[nombre](folds_aleatorios, nombre)

    # macro-F1 media con la validacion correcta (ya calculada antes)
    f1_por_batches = resumen_cv.macro_f1_media[resumen_cv.model .== nombre][1]

    # macro-F1 en test: si ya se calculo en el apartado 4 se reutiliza
    if any(resultados_test.model .== nombre)
        f1_test = resultados_test.macro_f1[resultados_test.model .== nombre][1]
    else
        f1_test = evaluadores[nombre](fold_final, nombre).macro_f1[1]
    end

    push!(tabla_validacion,
        (nombre, f1_por_batches, mean(resultados_aleatorios.macro_f1), f1_test))
end

println("\n========== VALIDACION ALEATORIA FRENTE A VALIDACION POR BATCHES ==========")
show(stdout, tabla_validacion; allrows=true, allcols=true, truncate=0)
println()


## 8.3 Grafico

posiciones_val = collect(1:nrow(tabla_validacion))

grafico_validacion = bar(posiciones_val .- 0.27, tabla_validacion.cv_aleatoria;
    bar_width=0.27, label="CV aleatoria (incorrecta)",
    xticks=(posiciones_val, tabla_validacion.model),
    ylims=(0, 1), ylabel="macro-F1",
    title="Validación aleatoria, validación por batches y test",
    size=(900, 500), left_margin=5Plots.mm)

bar!(grafico_validacion, posiciones_val, tabla_validacion.cv_por_batches;
    bar_width=0.27, label="CV por batches (correcta)")

bar!(grafico_validacion, posiciones_val .+ 0.27, tabla_validacion.test;
    bar_width=0.27, label="Test (batch 10)")

savefig(grafico_validacion, "figuras/validacion_aleatoria_vs_batches.png")
display(grafico_validacion)
