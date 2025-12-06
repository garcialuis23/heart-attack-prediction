# Predicción de Enfermedad Cardíaca con Random Forest

## 📊 Resumen del Proyecto
Proyecto de clasificación binaria para predecir enfermedad cardíaca usando **Random Forest**, alcanzando **90% de accuracy** en Kaggle.

**Dataset**: 735 registros de entrenamiento, 13 variables | **Target**: HeartDisease (0=No Risk, 1=Risk)  
**Desbalance de clases**: 45% No Risk / 55% Risk → Ratio 1:1.2 (leve desbalanceo)

---

## 🔍 Análisis Exploratorio de Datos (EDA)

### 1. Análisis de Calidad de Datos
✅ **Sin valores nulos** en ninguna columna  
✅ **0 filas duplicadas** - Dataset limpio  
📊 **Variables**: 7 categóricas + 4 numéricas (+ id + target)

**Variables Categóricas**: Sex, ChestPainType, RestingECG, ExerciseAngina, ST_Slope, FastingBS  
**Variables Numéricas**: Age, RestingBP, Cholesterol, MaxHR, Oldpeak

---

### 2. Visualizaciones para Entender los Datos

#### **Histogramas - Distribución de Variables**
```python
heart_df.hist(bins=50, figsize=(20, 15))
```
- **Age**: Mayoría entre 50-60 años
- **Cholesterol**: Distribución normal, algunos valores en 0 (datos faltantes codificados)
- **MaxHR**: Pico alrededor de 140-160
- **Oldpeak**: Concentrado en valores bajos (0-2)

#### **Boxplots - Detección de Outliers**
```python
sns.boxplot(y=heart_df['Age'])
```
- **Age**: Pocos outliers, datos bien distribuidos
- **RestingBP**: Algunos valores extremos
- **MaxHR**: Outliers en valores bajos (<100)

#### **Gráficos de Dispersión**
```python
heart_df.plot(kind='scatter', x='Cholesterol', y='HeartDisease')
```
- Relación entre Cholesterol y riesgo cardíaco
- Los valores de Cholesterol en 0 no predicen bien

#### **Gráfico de Pastel - Distribución Target**
- 45% No Risk (clase 0) - 332 casos
- 55% Risk (clase 1) - 403 casos
- Leve desbalance manejado con `class_weight='balanced'`

---

### 3. Análisis de Correlación y Feature Selection

#### **Matriz de Correlación (Heatmap)**
```python
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm')
```
**Correlaciones más fuertes con HeartDisease:**
- ST_Slope: **0.50** ⭐ (más importante)
- ExerciseAngina: **0.48**
- Oldpeak: **0.39**
- MaxHR: **-0.37** (correlación negativa)
- ChestPainType: **0.36**
- FastingBS: **0.26**
- Sex: **0.26**
- Age: **0.24**

**Criterio de selección**: Correlación absoluta > 0.24

#### **Mutual Information (MI) Scores**
```python
mi_scores = mutual_info_classif(heart_df_encoded, heart_df['HeartDisease'])
```
**Ranking por capacidad predictiva:**
1. ST_Slope: **0.227** - Pendiente del segmento ST
2. ChestPainType: **0.156** - Tipo de dolor de pecho
3. ExerciseAngina: **0.129** - Angina inducida por ejercicio
4. MaxHR: **0.112** - Frecuencia cardíaca máxima
5. Oldpeak: **0.103** - Depresión ST inducida por ejercicio

**Decisión final**: Seleccionamos **7 features** que tienen correlación > 0.24

---

### 4. PCA - Reducción de Dimensionalidad

#### **Varianza Explicada por Componente**
```python
pca = PCA()
X_pca_transformed = pca.fit_transform(X_scaled)
```
- **PC1**: ~28% de varianza
- **PC2**: ~15% de varianza
- **Primeras 5 componentes**: ~75% de varianza
- **Primeras 7 componentes**: ~90% de varianza

#### **Proyección 2D de las Clases**
- Visualización con los 2 primeros componentes principales
- Se observa cierta separación entre clase 0 (No Risk) y clase 1 (Risk)
- No hay separación perfecta → problema no trivial

**Conclusión del PCA**: Las 7 variables seleccionadas capturan la mayor parte de la información relevante

---

## 🧹 Preparación de Datos

### Pipeline de Limpieza

#### **1. Limpieza Básica**
```python
train_df.columns = train_df.columns.str.strip()
```
- Eliminamos espacios en nombres de columnas
- Aseguramos consistencia entre train y test

#### **2. Selección de Features Basada en EDA**
**De 11 variables → 7 variables seleccionadas:**

| Variable | Tipo | Correlación | MI Score | Seleccionada |
|----------|------|-------------|----------|--------------|
| ST_Slope | Categórica | 0.50 | 0.227 | ✅ |
| ExerciseAngina | Categórica | 0.48 | 0.129 | ✅ |
| Oldpeak | Numérica | 0.39 | 0.103 | ✅ |
| MaxHR | Numérica | -0.37 | 0.112 | ✅ |
| FastingBS | Binaria | 0.26 | 0.043 | ✅ |
| Sex | Binaria | 0.26 | 0.040 | ✅ |
| Age | Numérica | 0.24 | 0.031 | ✅ |
| ChestPainType | Categórica | 0.36 | 0.156 | ❌ |
| Cholesterol | Numérica | 0.08 | 0.074 | ❌ |
| RestingBP | Numérica | 0.15 | 0.027 | ❌ |
| RestingECG | Categórica | 0.18 | - | ❌ |

**Criterio**: Correlación absoluta > 0.24 con HeartDisease

#### **3. Codificación de Variables Categóricas**

**Método usado (Modelo Final): Factorize**
```python
for col in categorical_cols:
    train_df_clean[col] = pd.factorize(train_df_clean[col])[0]
```
✅ Simple y rápido  
✅ Convierte: M/F → 0/1, Y/N → 0/1, Up/Flat/Down → 0/1/2  
✅ Funciona bien con Random Forest

**Alternativa probada: One-Hot Encoding**
```python
pd.get_dummies(train_df_clean, columns=categorical_cols, drop_first=True)
```
✅ Crea columnas binarias (Sex_M, ExerciseAngina_Y, ST_Slope_Up, ST_Slope_Down)  
✅ No asume orden entre categorías  
✅ `drop_first=True` evita multicolinealidad  
⚠️ Aumenta dimensionalidad (7 → ~10 columnas)

#### **4. División Train/Validation**
```python
train_test_split(train_X, train_Y, train_size=0.8, stratify=train_Y)
```
- 80% entrenamiento (588 registros)
- 20% validación (147 registros)
- `stratify=train_Y` mantiene proporción de clases

---

## 🌲 Selección del Modelo: Random Forest

### ¿Por Qué Random Forest?

#### **Ventajas Clave**

1. **🛡️ Robusto ante Overfitting**
   - Usa 200 árboles de decisión independientes
   - Cada árbol se entrena con muestra aleatoria (bootstrap)
   - Predicción final = votación/promedio de todos los árboles
   - Reduce varianza significativamente

2. **🔄 Maneja Datos No Lineales**
   - No asume relaciones lineales entre variables
   - Captura interacciones complejas automáticamente
   - Ideal para datos médicos con patrones no obvios

3. **⚖️ Balance de Clases**
   - Dataset con 45% No Risk / 55% Risk
   - `class_weight='balanced'` ajusta pesos automáticamente
   - Evita sesgo hacia clase mayoritaria

---

## 📈 Resultados y Comparación de Modelos

### Comparativa de Modelos Probados

| Modelo | Features | Encoding | Kaggle Score | Observaciones |
|--------|----------|----------|--------------|---------------|
| **Random Forest** | **7** | **Factorize** | **0.90** | ✅ **Modelo final óptimo** |
| Random Forest | 10 | Factorize | 0.88 | Más features = peor resultado |
| Random Forest | 7 | One-Hot | ~0.90 | Similar, más complejo |
| Decision Tree | 8 | Factorize | 0.84 | Con pre/post poda |
| SVM (RBF) | 8 | StandardScaler | ~0.90 | Requiere más preprocesamiento |
| KNN | 7 | Factorize | 0.78 | No generaliza bien |

**Conclusión**: Simplicidad (7 features + factorize) venció a complejidad

---

### Métricas del Modelo Final

#### **Validación Interna (147 muestras)**
- **Accuracy**: ~90%
- **F1-Score**: Alto (balance precisión-recall)
- **Precision**: Alta (pocos falsos positivos)
- **Recall**: Alta (detecta la mayoría de casos positivos)

#### **Kaggle Public Leaderboard**
- **Score Final**: **0.90** (90% accuracy)
- Predicciones en 315 casos de test
- Submission: `random_forest_submission.csv`

---

### Distribución de Predicciones

**En Validation Set:**
- Clase 0 (No Risk): ~45%
- Clase 1 (Risk): ~55%
- Similar a distribución original → Modelo no está sesgado

**En Test Set:**
- Predicciones balanceadas según patrones aprendidos
- Archivo generado: `data/processed/random_forest_submission.csv`*

```python
RandomForestClassifier(
    random_forest = RandomForestClassifier(
    n_estimators=200,         # 200 árboles
    max_depth=15,             # Profundidad moderada
    min_samples_split=10,     # Mínimo para dividir
    min_samples_leaf=5,      # Mínimo en hojas
    class_weight='balanced',  # Balance de clases
    random_state=42,
    n_jobs=-1                 # Usar todos los cores
)
```
---

## 🎯 Conclusiones y Aprendizajes

### ✅ Lo que Funcionó

1. **EDA Exhaustivo con Múltiples Visualizaciones**
   - Histogramas revelaron distribuciones de variables
   - Boxplots detectaron outliers
   - Correlación + MI identificaron features clave
   - PCA validó que 7 variables capturan ~90% de información

2. **Feature Selection Basada en Datos**
   - Correlación > 0.24 como criterio
   - Reducir de 11 a 7 features mejoró el modelo
   - Eliminar ruido > incluir todo

3. **Random Forest Simple y Bien Configurado**
   - 200 árboles con `max_depth=15` evitó overfitting
   - `class_weight='balanced'` manejó el desbalanceo
   - Superó modelos complejos (ensembles fallaron)

4. **Codificación Apropiada**
   - Factorize funcionó excelente (simple y rápido)
   - One-Hot Encoding válido pero más complejo

---

### 📚 Lecciones Aprendidas

**Del EDA:**
- Visualizar datos es crucial antes de modelar
- Variables con baja correlación añaden ruido
- Mutual Information complementa correlación

**Del Modelado:**
- Simplicidad > Complejidad (7 features > 10 features)
- Balance de clases es crítico en problemas médicos
- Validación estratificada evita sorpresas

**De los Experimentos:**
- Feature engineering no siempre ayuda
- Más árboles/profundidad no garantiza mejora
- Ensemble complejo (RF+SVM+XGBoost) falló → 0.81

---

### 🚀 Factores Clave del Éxito

🎯 **90% Accuracy** logrado por:
- Análisis visual profundo de los datos
- Selección inteligente de 7 features
- Random Forest con parámetros balanceados
- Validación rigurosa 80/20 estratificada
4. Reentrenar en todos los datos para predicción final

---

## 📈 Resultados

| Modelo | Kaggle Score | Observaciones |
|--------|--------------|---------------|
| **Random Forest** | **0.90** | ✅ **Modelo final** |
| Decision Tree | 0.84 | Optimizado con pre/post poda |
| SVM | ~0.90 | Requiere StandardScaler |

### Métricas
- **Accuracy validación**: 90%
- **F1-Score**: Alto (balance precisión-recall)
- **Kaggle Public Score**: **0.90**

---

## 🎯 Conclusiones

### ✅ Lo que Funcionó
- **Feature selection**: Menos variables = mejor modelo
- **Random Forest simple**: Superó a ensembles complejos
- **Balance de clases**: `class_weight='balanced'` fue clave

### 📚 Aprendizajes
- EDA guió la selección de features correctas
- Simplicidad > Complejidad
- Validación cruzada evitó overfitting

---

## 🔧 Tecnologías
**Python**: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## 📁 Archivos Principales
- `notebooks/exploratory_analysis.ipynb` - EDA con MI y correlación
- `models/random-forest.ipynb` - **Modelo final 0.90**
- `data/processed/random_forest_submission.csv` - Predicciones

---

**Score Final: 0.90** 🎉
