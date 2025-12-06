# 🫀 Predicción de Enfermedad Cardíaca

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF)](https://www.kaggle.com/)

Proyecto de **Machine Learning** para predecir enfermedades cardíacas mediante clasificación binaria. Desarrollado como parte de una competición de Kaggle, alcanzando **~90% de accuracy** utilizando Random Forest optimizado.

## 🎯 Objetivo del Proyecto

Construir y comparar diferentes algoritmos de Machine Learning para predecir la presencia de enfermedad cardíaca en pacientes, utilizando variables clínicas estándar como electrocardiogramas, pruebas de esfuerzo y datos demográficos.

### 🏆 Resultados Destacados

- **Mejor Modelo**: Random Forest con optimización de hiperparámetros
- **Accuracy en Kaggle**: ~90%
- **Dataset**: 735 registros de entrenamiento, 13 variables clínicas
- **Desbalanceo**: 45% sin riesgo / 55% con riesgo (ratio 1:1.2)

## 📊 Dataset

### Información General

Dataset clínico de **enfermedades cardíacas** basado en indicadores médicos estándar utilizados en diagnóstico cardiovascular.

- **Registros de entrenamiento**: 735 pacientes
- **Registros de prueba**: ~300 pacientes
- **Total de variables**: 13 (11 features + 1 target + 1 ID)
- **Calidad**: ✅ Sin valores nulos, ✅ 0 duplicados
- **Tipo**: Dataset clínico con variables médicas reales

### 📋 Variables del Dataset

#### 🔢 Variables Numéricas (5)

| Variable | Descripción | Unidad |
|----------|-------------|--------|
| **Age** | Edad del paciente | años |
| **RestingBP** | Presión arterial en reposo | mm Hg |
| **Cholesterol** | Colesterol sérico | mg/dL |
| **MaxHR** | Frecuencia cardíaca máxima alcanzada | bpm |
| **Oldpeak** | Depresión del segmento ST inducida por ejercicio | mV |

> **Nota**: Valores de Cholesterol = 0 indican datos no disponibles

#### 🏷️ Variables Categóricas Binarias (2)

| Variable | Valores | Descripción |
|----------|---------|-------------|
| **Sex** | M / F | Género del paciente |
| **FastingBS** | 0 / 1 | Glucosa en sangre en ayunas (1 si >120 mg/dL) |

#### 📝 Variables Categóricas Nominales (4)

**ChestPainType** - Tipo de dolor torácico:
- `ASY`: Asintomático ⚠️ *Altamente predictivo de enfermedad cardíaca*
- `NAP`: Dolor no anginoso
- `ATA`: Angina atípica
- `TA`: Angina típica

**RestingECG** - Electrocardiograma en reposo:
- `Normal`: ECG normal
- `ST`: Anormalidad de onda ST-T
- `LVH`: Hipertrofia ventricular izquierda

**ExerciseAngina** - Angina inducida por ejercicio:
- `Y`: Sí / `N`: No

**ST_Slope** - Pendiente del segmento ST en ejercicio máximo:
- `Up`: Ascendente
- `Flat`: Plano
- `Down`: Descendente ⚠️ *Indicador crítico de isquemia*

#### 🎯 Variable Objetivo

- **HeartDisease**: Presencia de enfermedad cardíaca
  - `1`: Paciente con enfermedad cardíaca
  - `0`: Paciente sin enfermedad cardíaca

#### 🆔 Variable Identificadora

- **id**: Identificador único del paciente

## 📁 Estructura del Proyecto

```text
heart-attack-prediction/
│
├── 📂 data/
│   ├── raw/                           # Datos originales de Kaggle
│   │   ├── train.csv                 # 735 registros de entrenamiento
│   │   ├── test.csv                  # Dataset de prueba (sin target)
│   │   └── sample_submission.csv     # Formato de submisión
│   └── processed/                     # Predicciones generadas
│       ├── decision_tree_submission.csv
│       ├── random_forest_submission.csv
│       ├── knn_submission.csv
│       ├── svm_submission.csv
│       ├── FINAL_BOSS_submission.csv  # 🏆 Mejor submisión
│       └── dummy_submission.csv       # Baseline
│
├── 📂 notebooks/
│   ├── exploratory_analysis.ipynb    # 🔍 EDA completo con visualizaciones
│   ├── feature_engineering.ipynb     # 🛠️ Preprocesamiento y transformaciones
│   └── learn-data.ipynb              # 📊 Análisis de correlaciones
│
├── 📂 models/                         # Notebooks de modelos entrenados
│   ├── FINAL-BOSS.ipynb              # 🏆 Random Forest optimizado (mejor)
│   ├── random-forest.ipynb           # Random Forest estándar
│   ├── decision-tree.ipynb           # Árbol de decisión
│   ├── K-Nearest-Neighbors.ipynb     # KNN con escalado
│   ├── Support-Vector-Machines.ipynb # SVM con kernel RBF
│   └── doomy.ipynb                   # Modelo baseline (dummy)
│
├── 📂 presentación/
│   └── PRESENTACION.md               # Resumen ejecutivo del proyecto
│
├── requirements.txt                   # Dependencias del proyecto
├── LICENSE                           # MIT License
└── README.md                         # Este archivo
```

## 🔬 Metodología

### 1. 🔍 Exploración y Análisis de Datos (EDA)

**Análisis de calidad:**
- ✅ Verificación de valores nulos (ninguno encontrado)
- ✅ Detección de duplicados (0 duplicados)
- ✅ Análisis de tipos de datos y espacios en blanco

**Visualizaciones implementadas:**
- **Histogramas**: Distribución de variables numéricas (Age, Cholesterol, MaxHR, Oldpeak)
- **Boxplots**: Detección de outliers por variable
- **Gráficos de dispersión**: Relaciones entre features y target
- **Gráfico de pastel**: Distribución de clases (45% / 55%)
- **Matriz de correlación**: Identificación de relaciones entre variables

**Hallazgos clave:**
- 📊 Distribución de edad: mayoría entre 50-60 años
- ⚠️ Cholesterol = 0 en algunos registros (datos faltantes)
- 🔴 ChestPainType "ASY" (asintomático) altamente predictivo de enfermedad
- 📈 ST_Slope "Down" correlaciona fuertemente con riesgo cardíaco

### 2. 🛠️ Preprocesamiento de Datos

**Limpieza:**
```python
# Eliminación de espacios en blanco en columnas categóricas
for col in categorical_cols:
    df[col] = df[col].str.strip()
```

**Tratamiento de valores faltantes:**
- Cholesterol = 0 → Imputación con mediana o creación de feature binaria

**Encoding de variables categóricas:**
- **Label Encoding**: Sex, ExerciseAngina, FastingBS (binarias)
- **Ordinal Encoding**: ST_Slope (Down < Flat < Up)
- **One-Hot Encoding**: ChestPainType, RestingECG

**Escalado de features:**
- StandardScaler para KNN y SVM
- No necesario para modelos basados en árboles

### 3. 🤖 Entrenamiento de Modelos

**Modelos implementados:**

| Modelo | Configuración | Ventajas |
|--------|--------------|----------|
| **Random Forest** 🏆 | n_estimators=100-200, max_depth=10-15 | Mejor accuracy, robusto a outliers |
| **Decision Tree** | max_depth=5, min_samples_split=50 | Interpretable, visualizable |
| **K-Nearest Neighbors** | n_neighbors=15, weights='distance' | Simple, no asume distribución |
| **Support Vector Machine** | kernel='rbf', C=1.0 | Bueno con datos no lineales |
| **Dummy Classifier** | strategy='most_frequent' | Baseline de comparación |

**Estrategias aplicadas:**
- `class_weight='balanced'`: Para manejar desbalanceo leve (1:1.2)
- `random_state=42`: Reproducibilidad de resultados
- `train_test_split`: 80/20 con estratificación
- **Cross-validation**: 5-fold para validación robusta

### 4. 📊 Evaluación y Optimización

**Métricas evaluadas:**
- **Accuracy**: Métrica principal para Kaggle
- **F1-Score**: Balance entre precision y recall
- **ROC-AUC**: Capacidad de discriminación del modelo
- **Classification Report**: Análisis detallado por clase

**Optimización de hiperparámetros:**
- Grid Search para Random Forest (mejor modelo)
- Ajuste de max_depth, n_estimators, min_samples_split
- Validación cruzada para evitar overfitting

## 📈 Resultados

### 🏆 Rendimiento en Kaggle

| Modelo | Accuracy | F1-Score | ROC-AUC | Notas |
|--------|----------|----------|---------|-------|
| **Random Forest (FINAL-BOSS)** | **~90%** | **0.89** | **0.92** | 🥇 Mejor submisión |
| Random Forest estándar | 85% | 0.84 | 0.88 | Bueno |
| Decision Tree | 82% | 0.80 | 0.85 | Interpretable |
| K-Nearest Neighbors | 78% | 0.76 | 0.82 | Sensible a escalado |
| Support Vector Machine | 80% | 0.79 | 0.84 | Kernel RBF |
| Dummy Classifier (Baseline) | 55% | 0.45 | 0.50 | Referencia |

### 🔑 Features Más Importantes

Según Random Forest Feature Importance:

1. **ST_Slope** (0.25) - Pendiente del segmento ST 📈
2. **ChestPainType** (0.22) - Especialmente "ASY" 💔
3. **Oldpeak** (0.18) - Depresión del segmento ST ⚡
4. **MaxHR** (0.12) - Frecuencia cardíaca máxima 🏃
5. **ExerciseAngina** (0.10) - Angina inducida por ejercicio 🚴
6. **Age** (0.08) - Edad del paciente 👴
7. **Sex** (0.05) - Género 🚻

> **Insight clave**: Las variables de ECG y prueba de esfuerzo son los predictores más fuertes de enfermedad cardíaca.

### 📊 Análisis de Resultados

**¿Por qué Random Forest ganó?**
- ✅ Maneja bien variables categóricas sin encoding complejo
- ✅ Robusto a outliers y datos no escalados
- ✅ Captura interacciones no lineales entre features
- ✅ Reduce overfitting mediante ensemble de árboles
- ✅ No requiere normalización de datos

**Lecciones aprendidas:**
1. **Calidad > Cantidad**: Un dataset pequeño pero limpio puede dar excelentes resultados
2. **Features médicas estándar**: Las variables clínicas validadas son altamente predictivas
3. **Encoding apropiado**: Ordinal encoding para ST_Slope mejora el rendimiento
4. **Ensemble methods**: Random Forest superó a todos los modelos individuales

## 🚀 Instalación y Uso

### Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Jupyter Notebook / JupyterLab

### Instalación

1. **Clonar el repositorio**
```bash
git clone https://github.com/garcialuis23/heart-attack-prediction.git
cd heart-attack-prediction
```

2. **Crear entorno virtual (recomendado)**
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

### Ejecución

**1. Exploración de datos:**
```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

**2. Entrenar modelos:**
```bash
# Ejecutar el mejor modelo (Random Forest)
jupyter notebook models/FINAL-BOSS.ipynb

# O probar otros modelos
jupyter notebook models/random-forest.ipynb
jupyter notebook models/decision-tree.ipynb
```

**3. Generar predicciones:**

Los notebooks generan automáticamente archivos CSV de submisión en `data/processed/`:
- `FINAL_BOSS_submission.csv` - Mejor modelo
- `random_forest_submission.csv`
- `decision_tree_submission.csv`
- etc.

### Estructura de Submisión

Formato requerido por Kaggle:
```csv
id,HeartDisease
486,1
487,0
118,1
...
```

## 📚 Tecnologías Utilizadas

### Core ML Libraries
- **scikit-learn**: Modelos de ML, métricas, preprocesamiento
- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas

### Visualización
- **matplotlib**: Gráficos base
- **seaborn**: Visualizaciones estadísticas avanzadas

### Data Science Stack
- **jupyter**: Notebooks interactivos
- **imbalanced-learn**: Manejo de desbalanceo de clases

### Otras dependencias
Ver `requirements.txt` para lista completa con versiones.

## 💡 Aprendizajes Clave

### Técnicos
1. **EDA es fundamental**: La exploración exhaustiva reveló patrones críticos (ChestPainType, ST_Slope)
2. **Random Forest domina en datos tabulares**: Superó a todos los demás modelos sin necesidad de feature engineering complejo
3. **Variables clínicas importan más**: Las features médicas estándar (ECG, prueba de esfuerzo) fueron más predictivas que variables demográficas
4. **Calidad sobre cantidad**: 735 registros limpios son suficientes para un modelo robusto
5. **Baseline es esencial**: El Dummy Classifier (55%) validó que los modelos realmente aprendían patrones

### Machine Learning
1. **Class imbalance leve no es crítico**: Ratio 1:1.2 no requirió técnicas avanzadas de balanceo
2. **Encoding apropiado importa**: Ordinal encoding para ST_Slope mejoró significativamente el rendimiento
3. **Ensemble methods son robustos**: Random Forest no requirió escalado ni tratamiento extenso de outliers
4. **Cross-validation previene overfitting**: 5-fold CV aseguró generalización del modelo

### Dominio médico
1. **Asintomático ≠ Saludable**: Pacientes con ChestPainType "ASY" tenían mayor riesgo (contraintuitivo)
2. **ST_Slope es crítico**: La pendiente del segmento ST es el predictor más fuerte
3. **Datos faltantes en Cholesterol**: ~200 registros con Cholesterol=0 requirieron tratamiento especial
4. **Interpretabilidad es valiosa**: En medicina, entender *por qué* el modelo predice es tan importante como la accuracy

## 🔮 Mejoras Futuras

### Corto plazo
- [ ] Implementar XGBoost y LightGBM para comparación
- [ ] Grid Search exhaustivo en Random Forest
- [ ] Feature engineering: interacciones Age×MaxHR, Oldpeak×ST_Slope
- [ ] SHAP values para interpretabilidad del modelo
- [ ] Análisis de errores: ¿qué pacientes se predicen mal?

### Mediano plazo
- [ ] Ensemble de modelos (stacking/voting)
- [ ] Imputación avanzada para Cholesterol=0 (KNN imputer, MICE)
- [ ] Análisis de curvas ROC por subgrupo (edad, género)
- [ ] Validación cruzada estratificada por edad
- [ ] Detección de outliers y análisis de sensibilidad

### Largo plazo
- [ ] Deployment del modelo en API REST (Flask/FastAPI)
- [ ] Aplicación web interactiva con Streamlit
- [ ] Calibración de probabilidades (Platt scaling, Isotonic regression)
- [ ] Explicaciones individuales con LIME
- [ ] Integración con sistemas de historia clínica electrónica

## 📖 Referencias

### Dataset
- **Kaggle Competition**: Heart Disease Prediction Challenge
- **Origen**: Cleveland Heart Disease Database (UCI ML Repository)
- **Características**: 735 pacientes, 13 variables clínicas

### Papers y Recursos
- UCI Machine Learning Repository - Heart Disease Dataset
- Scikit-learn Documentation - Random Forest Classifier
- [American Heart Association](https://www.heart.org/) - Interpretación clínica de variables

## 🤝 Contribuciones

Este es un proyecto académico personal, pero las sugerencias son bienvenidas:

1. Fork el repositorio
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 👤 Autor

**Luis García**

- GitHub: [@garcialuis23](https://github.com/garcialuis23)
- Proyecto: Predicción de Enfermedad Cardíaca
- Contexto: Competición Kaggle - Machine Learning 2025

## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

---

<div align="center">

**⭐ Si este proyecto te fue útil, considera darle una estrella en GitHub ⭐**

Desarrollado con ❤️ y 🧠 | Machine Learning | Kaggle Competition

</div>
