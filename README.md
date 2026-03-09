# Parcial — Inteligentes 2
**Autor:** David Ramirez Cruz  
**Fecha:** Marzo 2026  
**Notebook:** `parcial.ipynb`

---

## Tabla de contenido
1. [Descripción general](#descripción-general)
2. [Requisitos](#requisitos)
3. [Punto 1 — Validación cruzada k-fold](#punto-1--validación-cruzada-k-fold-naive-bayes-gaussiano-vs-ridge)
4. [Punto 2 — K-NN con Bootstrapping](#punto-2--clasificador-k-nn-con-bootstrapping)
5. [Punto 3 — Comparación de clasificadores](#punto-3--comparación-de-clasificadores)

---

## Descripción general

Este notebook implementa desde cero (sin librerías de ML salvo para cargar el dataset) tres clasificadores clásicos y los evalúa sobre el dataset **Iris** de Fisher usando técnicas de validación rigurosas:

| Punto | Clasificadores | Método de evaluación | Dataset |
|---|---|---|---|
| 1 | Naive Bayes Gaussiano, Ridge | K-fold cross-validation | Iris versicolor vs virginica (2 clases) |
| 2 | K-NN | Bootstrapping OOB | Iris completo (3 clases) |
| 3 | Geométrico, Bayesiano, K-NN | Análisis teórico comparativo | — |

---

## Requisitos

```
numpy
matplotlib
pandas
scikit-learn   ← solo para cargar el dataset (load_iris)
```

Instalar con:
```bash
pip install numpy matplotlib pandas scikit-learn
```

---

## Punto 1 — Validación cruzada k-fold: Naive Bayes Gaussiano vs Ridge

### Dataset
Se carga el dataset Iris completo y se filtran **solo las clases versicolor (1) y virginica (2)**, descartando setosa. Se usan las **4 características** originales (longitud/ancho de sépalo y pétalo).

```python
mask = iris.target != 0   # descarta setosa (clase 0)
X_bin = iris.data[mask]   # shape: (100, 4)
y_bin = iris.target[mask] # etiquetas: {1, 2}
```

Los datos se permutan aleatoriamente antes de iniciar la validación para evitar sesgos de ordenamiento.

---

### Función `standardize(X_train, X_test)`

Estandariza las features usando **únicamente** la media y desviación estándar del conjunto de entrenamiento del fold actual. Esto evita *data leakage* (fuga de información del conjunto de prueba al entrenamiento).

**Fórmula:**

$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

```python
mean = X_train.mean(axis=0)
std  = X_train.std(axis=0) + 1e-8   # +1e-8 evita división por cero
X_train_std = (X_train - mean) / std
X_test_std  = (X_test  - mean) / std
```

El `+1e-8` es un suavizado numérico que protege contra features con varianza cero.

---

### Función `kfold_split(n_samples, k)`

Divide los `n` índices en `k` bloques consecutivos de tamaño `n // k`. Para cada fold `i`, el bloque `i` es el conjunto de prueba y el resto es entrenamiento.

```
Fold 0: test=[0..19],   train=[20..99]
Fold 1: test=[20..39],  train=[0..19, 40..99]
...
Fold k-1: test=[80..99], train=[0..79]
```

El último fold absorbe los índices restantes si `n` no es divisible exactamente entre `k`.

---

### Función `confusion_matrix_manual(y_true, y_pred, classes)`

Construye la matriz de confusión sin librerías. Para cada par `(real, predicho)` incrementa la celda correspondiente:

```
              pred=1  pred=2
  real=1  [ VP      FN  ]
  real=2  [ FP      VN  ]
```

Devuelve un array NumPy de forma `(n_clases, n_clases)`.

---

### Función `evaluate_kfold(X, y, classifier, k)`

Orquesta el ciclo completo de k-fold:

1. Genera los `k` pares de índices con `kfold_split`.
2. Por cada fold: estandariza → entrena → predice → calcula accuracy y matriz de confusión.
3. Devuelve: lista de accuracies por fold, accuracy media, varianza entre folds y matriz de confusión promedio.

**Accuracy de un fold:**

$$\text{acc}_i = \frac{\text{predicciones correctas en fold } i}{|\text{fold } i|}$$

**Accuracy media y varianza entre folds:**

$$\bar{\text{acc}} = \frac{1}{k}\sum_{i=1}^{k} \text{acc}_i \qquad \text{Var} = \frac{1}{k}\sum_{i=1}^{k}(\text{acc}_i - \bar{\text{acc}})^2$$

---

### Clasificador `GaussianNaiveBayes`

Implementación desde cero del teorema de Bayes con likelihood gaussiana.

**Teorema de Bayes:**

$$P(c \mid x) \propto P(c) \cdot P(x \mid c)$$

**Supuesto gaussiano por feature:**

$$P(x_j \mid c) = \frac{1}{\sqrt{2\pi\sigma_{cj}^2}} \exp\!\left(-\frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2}\right)$$

**Supuesto Naive (independencia condicional):**

$$P(x \mid c) = \prod_{j=1}^{d} P(x_j \mid c)$$

**Log-verosimilitud (para evitar underflow numérico):**

$$\log P(x \mid c) = \sum_{j=1}^{d} \left[ -\frac{1}{2}\log(2\pi\sigma_{cj}^2) - \frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2} \right]$$

**Regla de decisión MAP:**

$$\hat{c} = \arg\max_c \left[\log P(c) + \log P(x \mid c)\right]$$

| Método | Descripción |
|---|---|
| `fit(X, y)` | Estima $P(c)$, $\mu_c$ y $\sigma_c$ para cada clase con una pasada sobre los datos |
| `_log_likelihood(x, c)` | Calcula $\log P(x \mid c)$ sumando las log-gaussianas de cada feature |
| `predict(X)` | Aplica la regla MAP a cada punto de prueba |

---

### Clasificador `RidgeClassifierManual`

Clasificador binario basado en mínimos cuadrados con regularización L2 (Ridge).

**Codificación de etiquetas:**

Las clases originales `{1, 2}` se mapean a `{-1, +1}` para formular el problema como regresión.

**Función de costo regularizada:**

$$J(w) = \|Xw - y\|^2 + \lambda\|w\|^2$$

**Solución analítica — ecuación normal regularizada:**

$$w^* = (X^\top X + \lambda I)^{-1} X^\top y$$

Se resuelve con `np.linalg.solve` (más estable numéricamente que invertir directamente).

**Regla de decisión:**

$$\hat{c} = \text{signo}(x \cdot w^*) \quad \rightarrow \quad \begin{cases} +1 & \text{si } x \cdot w^* \geq 0 \\ -1 & \text{si } x \cdot w^* < 0 \end{cases}$$

El parámetro `lam=1.0` (λ) controla la fuerza de la regularización: valores grandes penalizan más los pesos y evitan sobreajuste.

| Método | Descripción |
|---|---|
| `__init__(lam)` | Almacena el hiperparámetro λ |
| `fit(X, y)` | Mapea etiquetas a {-1,+1}, forma la matriz $A = X^\top X + \lambda I$ y resuelve el sistema |
| `predict(X)` | Calcula $Xw^*$ y asigna clase según el signo |

---

### Evaluación y gráficas (Punto 1)

Se evalúan los dos clasificadores para `k ∈ {2, 5, 10}`. Por cada combinación se reporta:

- **Accuracy por fold** y **accuracy media**
- **Varianza entre folds** σ²
- **Matriz de confusión promedio** sobre los k folds

La gráfica de barras muestra la accuracy media con barras de error = σ (desviación estándar) para cada valor de k y cada clasificador.

---

## Punto 2 — Clasificador K-NN con Bootstrapping

### Dataset
Se usa el dataset Iris **completo**: 150 muestras, 4 features, **3 clases** (setosa, versicolor, virginica).

---

### Clasificador `KNNClassifier`

Implementación desde cero de K-Nearest Neighbors.

**Distancia Euclidiana entre dos puntos:**

$$d(x, x') = \sqrt{\sum_{j=1}^{d}(x_j - x'_j)^2}$$

**Regla de predicción — voto mayoritario:**

$$\hat{c} = \arg\max_c \sum_{i \in \mathcal{N}_k(x)} \mathbf{1}[y_i = c]$$

donde $\mathcal{N}_k(x)$ es el conjunto de los $k$ puntos de entrenamiento más cercanos a $x$.

| Método | Descripción |
|---|---|
| `fit(X, y)` | Guarda el conjunto de entrenamiento (no hay parámetros que aprender) |
| `_distances(x)` | Calcula distancia euclidiana de `x` a todos los puntos del training set |
| `_predict_one(x)` | Encuentra los k vecinos más cercanos y aplica voto mayoritario con `np.bincount` |
| `predict(X)` | Aplica `_predict_one` a cada fila del array de entrada |

---

### Función `bootstrap_evaluate_knn`

Estima la accuracy de K-NN mediante **bootstrapping Out-Of-Bag (OOB)**.

**Procedimiento por iteración:**

1. **Bootstrap sample:** se seleccionan `n` índices con reemplazo de los `n` ejemplos disponibles. En promedio, ~63.2% de los ejemplos únicos son seleccionados.

2. **Conjunto OOB:** los ejemplos **no seleccionados** (~36.8% del total) forman el conjunto de prueba. Son ejemplos que el modelo nunca vio durante el entrenamiento de esa iteración.

3. **Estandarización:** se calculan media y σ únicamente sobre el bootstrap train y se aplican a ambos conjuntos.

4. Se entrena `KNNClassifier(k=k_neighbors)` y se evalúa sobre los ejemplos OOB.

**Estimador de accuracy OOB:**

$$\hat{\text{acc}}_{\text{OOB}} = \frac{1}{B}\sum_{b=1}^{B} \text{acc}_b^{\text{OOB}}$$

donde $B = 150$ iteraciones bootstrap.

Se reporta también la desviación estándar $\sigma$ del estimador, que mide la **varianza** de la evaluación.

---

### Gráficas (Punto 2)

Se evalúan valores de k de 1 a 30. Las dos gráficas generadas son:

**Gráfica izquierda — Accuracy OOB media vs k:**
- Línea con marcadores: accuracy media por cada valor de k.
- Banda ±1σ: intervalo de confianza del estimador bootstrap.
- Región roja (k ≤ 3): zona de **sobreajuste** — alta varianza, el modelo memoriza el training set.
- Región naranja (k ≥ 21): zona de **subajuste** — frontera demasiado suave, alto sesgo.
- Línea verde punteada: mejor k encontrado.

**Gráfica derecha — Desviación estándar vs k:**
- Muestra cómo la varianza del estimador decrece al aumentar k (mayor suavizado = menos volatilidad pero más sesgo).

---

## Punto 3 — Comparación de clasificadores

### 3.1 Suposiciones

| Clasificador | Suposición central |
|---|---|
| **Geométrico (Ridge)** | Clases linealmente separables; la frontera óptima es un hiperplano; los pesos deben ser pequeños (λ). |
| **Bayesiano (Naive Bayes)** | $P(x_j \mid c) \sim \mathcal{N}(\mu_{cj}, \sigma_{cj})$; features independientes dado $c$. |
| **K-NN** | Puntos cercanos pertenecen a la misma clase; sin supuestos paramétricos. |

### 3.2 Costo computacional

| Fase | Ridge | Naive Bayes | K-NN |
|---|---|---|---|
| **Entrenamiento** | $O(d^2 n + d^3)$ | $O(n \cdot d)$ | $O(1)$ |
| **Predicción** | $O(d)$ | $O(d \cdot C)$ | $O(n \cdot d)$ |
| **Memoria** | $O(d)$ | $O(d \cdot C)$ | $O(n \cdot d)$ |

### 3.3 Efecto de la dimensionalidad

- **Ridge:** robusto gracias a la regularización; funciona bien con $d \gg n$.
- **Naive Bayes:** escala linealmente en parámetros; el supuesto de independencia actúa como regularizador natural.
- **K-NN:** sufre gravemente la **maldición de la dimensionalidad** — las distancias euclidianas pierden discriminabilidad cuando $d$ es grande.

### 3.4 Ejemplos de aplicación (contexto colombiano)

| Clasificador | Aplicación |
|---|---|
| Ridge | Detección de fraude bancario en tiempo real (Bancolombia/Davivienda) — predicción en microsegundos con un solo producto punto. |
| Naive Bayes | Clasificación de noticias falsas en WhatsApp durante campañas electorales — funciona bien con texto y pocos datos etiquetados. |
| K-NN | Recomendación de cultivos según características del lote (temperatura, pH, altitud) — aprovecha analogías locales sin modelado global. |

---

## Estructura del notebook

```
parcial.ipynb
│
├── Punto 1
│   ├── [Celda] Importaciones y carga de datos (versicolor vs virginica)
│   ├── [Celda] Utilidades k-fold: standardize, confusion_matrix_manual, kfold_split, evaluate_kfold
│   ├── [Celda] Clase GaussianNaiveBayes
│   ├── [Celda] Clase RidgeClassifierManual
│   ├── [Celda] Evaluación para k ∈ {2, 5, 10} + gráfica
│   └── [Markdown] Discusión varianza–costo computacional
│
├── Punto 2
│   ├── [Celda] Carga datos Iris completo (3 clases)
│   ├── [Celda] Clase KNNClassifier
│   ├── [Celda] Función bootstrap_evaluate_knn + evaluación k=1..30
│   ├── [Celda] Gráficas accuracy OOB y varianza vs k
│   └── [Markdown] Conclusiones sobreajuste/subajuste
│
└── Punto 3
    ├── [Markdown] Suposiciones de cada modelo
    ├── [Markdown] Requerimientos de entrenamiento
    ├── [Markdown] Efecto de la dimensionalidad
    └── [Markdown] Ejemplos realistas de aplicación
```
