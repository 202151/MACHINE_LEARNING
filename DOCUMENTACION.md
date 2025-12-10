#  Sistema de Predicción de Diabetes con Machine Learning

##  Descripción del Proyecto

Este proyecto implementa un sistema completo de **clasificación supervisada** para predecir si un paciente tiene diabetes, utilizando el dataset de **Pima Indians Diabetes**. El sistema incluye:

- **3 Notebooks Jupyter** con el entrenamiento y evaluación de cada modelo
- **Aplicación Web** interactiva para realizar predicciones
- **API REST** con Flask para servir los modelos

---

##  Estructura del Proyecto

```
temporal/
├──  diabetes.csv              # Dataset de diabetes
├──  requirements.txt          # Dependencias Python
├──  DOCUMENTACION.md          # Este archivo
│
├──  notebooks/                # Notebooks de entrenamiento
│   ├── 01_Regresion_Logistica_Diabetes.ipynb
│   ├── 02_Arbol_Decision_Diabetes.ipynb
│   └── 03_Random_Forest_Diabetes.ipynb
│
├──  modelos/                  # Modelos y scalers exportados
│   ├── modelo_regresion_logistica.pkl
│   ├── scaler_regresion_logistica.pkl
│   ├── modelo_arbol_decision.pkl
│   ├── scaler_arbol_decision.pkl
│   ├── modelo_random_forest.pkl
│   └── scaler_random_forest.pkl
│
├──  app_web/                  # Aplicación web
│   ├── app.py                   # API Flask
│   ├── index.html               # Página principal
│   ├── css/
│   │   └── styles.css           # Estilos CSS
│   └── js/
│       └── app.js               # JavaScript frontend
│
└──  guias/                    # Notebooks de referencia
    ├── 01_Regresion Logistica_Titanic (1).ipynb
    ├── 01_Arbol_de_Desicion_Titanic.ipynb
    └── 01_RandomForest_Titanic.ipynb
```

---

##  Guía de Instalación y Ejecución

### 1️ Prerrequisitos

Asegúrate de tener instalado:
- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Git (opcional)

### 2️ Instalar Dependencias

```bash
cd /Users/MARIA_JESUS/Documents/richar/temporal

# Crear entorno virtual (recomendado)
python3 -m venv venv

# .\venv\Scripts\activate  # En Windows

# Instalar dependencias
pip install -r requirements.txt
```

### 3️ Ejecutar los Notebooks (Entrenar Modelos)

```bash
# Iniciar Jupyter Notebook
jupyter notebook notebooks/
```

** IMPORTANTE:** Debes ejecutar los 3 notebooks en orden para generar los modelos:

1. `01_Regresion_Logistica_Diabetes.ipynb`
2. `02_Arbol_Decision_Diabetes.ipynb`
3. `03_Random_Forest_Diabetes.ipynb`

Cada notebook:
1. Carga y limpia los datos
2. Entrena el modelo correspondiente
3. Evalúa el rendimiento
4. Exporta el modelo y scaler a la carpeta `modelos/`

### 4️ Iniciar la Aplicación Web

```bash
# Navegar a la carpeta de la aplicación
cd app_web

# Iniciar el servidor Flask
python app.py
```

El servidor se iniciará en: **http://localhost:5000**

### 5️ Abrir en el Navegador

Abre tu navegador y ve a: `http://localhost:5000`

---

##  Guía de Pruebas

### Datos de Prueba Predefinidos

La aplicación incluye datos de prueba que puedes cargar desde la consola del navegador:

```javascript
// Caso con ALTA probabilidad de diabetes
loadTestData("diabetico")

// Caso con BAJA probabilidad de diabetes
loadTestData("saludable")

// Caso límite (resultado incierto)
loadTestData("limite")
```

### Casos de Prueba Manuales

| Caso | Embarazos | Glucosa | Presión | Piel | Insulina | BMI | Pedigrí | Edad | Resultado Esperado |
|------|-----------|---------|---------|------|----------|-----|---------|------|-------------------|
| Diabético | 6 | 168 | 74 | 35 | 0 | 38.0 | 0.537 | 50 | **Positivo** |
| Saludable | 1 | 85 | 66 | 29 | 0 | 26.6 | 0.351 | 31 | **Negativo** |
| Límite | 3 | 126 | 88 | 41 | 235 | 32.5 | 0.704 | 27 | **Variable** |

### Probar Cada Modelo

1. **Regresión Logística:**
   - Selecciona "Regresión Logística" en el formulario
   - Ingresa los datos de prueba
   - Haz clic en "Predecir Diabetes"
   - Observa el resultado y las probabilidades

2. **Árbol de Decisión:**
   - Selecciona "Árbol de Decisión"
   - Usa los mismos datos
   - Compara el resultado

3. **Random Forest:**
   - Selecciona "Random Forest"
   - Usa los mismos datos
   - Compara el resultado

4. **Comparar Todos:**
   - Haz clic en "Comparar Todos"
   - Verás los resultados de los 3 modelos simultáneamente

---

##  Descripción del Dataset

El dataset contiene **768 muestras** con **8 características** y **1 variable objetivo**:

| Variable | Descripción | Rango |
|----------|-------------|-------|
| **Pregnancies** | Número de embarazos | 0 - 17 |
| **Glucose** | Glucosa plasmática (mg/dL) | 0 - 199 |
| **BloodPressure** | Presión arterial diastólica (mm Hg) | 0 - 122 |
| **SkinThickness** | Espesor del pliegue cutáneo (mm) | 0 - 99 |
| **Insulin** | Insulina sérica (mu U/ml) | 0 - 846 |
| **BMI** | Índice de masa corporal | 0 - 67.1 |
| **DiabetesPedigreeFunction** | Función de pedigrí | 0.078 - 2.42 |
| **Age** | Edad (años) | 21 - 81 |
| **Outcome** | 0 = No Diabetes, 1 = Diabetes | 0 o 1 |

---

##  Pipeline de Preprocesamiento

### 1. Carga de Datos
```python
datos = pd.read_csv('diabetes.csv')
```

### 2. Limpieza de Datos (CRÍTICO)

Los valores **0** en las columnas `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` y `BMI` son errores de captura:

```python
# Reemplazar 0 por NaN
columnas_con_errores = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in columnas_con_errores:
    datos[col] = datos[col].replace(0, np.nan)

# Imputar con el promedio
for col in columnas_con_errores:
    promedio = datos[col].mean()
    datos[col].fillna(promedio, inplace=True)
```

### 3. Separación de Características y Etiquetas
```python
X = datos.drop(['Outcome'], axis=1)
y = datos['Outcome']
```

### 4. División Train/Test
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### 5. Normalización (StandardScaler)
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

##  Modelos Implementados

### 1. Regresión Logística

```python
from sklearn.linear_model import LogisticRegression
modelo_lr = LogisticRegression(max_iter=1000, random_state=42)
modelo_lr.fit(X_train_scaled, y_train)
```

**Características:**
- Modelo lineal basado en la función logística
- Fácil de interpretar
- Rápido de entrenar
- Accuracy esperado: ~75-78%

### 2. Árbol de Decisión

```python
from sklearn.tree import DecisionTreeClassifier
modelo_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
modelo_dt.fit(X_train_scaled, y_train)
```

**Características:**
- Modelo basado en reglas jerárquicas
- Altamente interpretable (se puede visualizar)
- No requiere normalización (aunque la usamos)
- Accuracy esperado: ~72-76%

### 3. Random Forest

```python
from sklearn.ensemble import RandomForestClassifier
modelo_rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
modelo_rf.fit(X_train_scaled, y_train)
```

**Características:**
- Conjunto de múltiples árboles de decisión
- Alta precisión y robustez
- Resistente al overfitting
- Accuracy esperado: ~76-80%

---

##  Métricas de Evaluación

### Accuracy Score
```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
```

### Matriz de Confusión
```python
from sklearn.metrics import confusion_matrix
mc = confusion_matrix(y_test, y_pred)
```

| | Pred: No Diabetes | Pred: Diabetes |
|---|---|---|
| **Real: No Diabetes** | TN (Verdaderos Negativos) | FP (Falsos Positivos) |
| **Real: Diabetes** | FN (Falsos Negativos) | TP (Verdaderos Positivos) |

### Classification Report
```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

---

##  Exportación de Modelos

```python
import joblib

# Guardar modelo
joblib.dump(modelo, 'modelos/modelo_nombre.pkl')

# Guardar scaler
joblib.dump(scaler, 'modelos/scaler_nombre.pkl')
```

---

##  API REST

### Endpoints Disponibles

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/` | Página principal (index.html) |
| GET | `/api/health` | Estado del servidor |
| GET | `/api/modelos` | Lista de modelos disponibles |
| POST | `/api/predecir` | Predicción con un modelo |
| POST | `/api/predecir_todos` | Predicción con todos los modelos |

### Ejemplo de Request

```bash
curl -X POST http://localhost:5000/api/predecir \
  -H "Content-Type: application/json" \
  -d '{
    "pregnancies": 2,
    "glucose": 120,
    "blood_pressure": 70,
    "skin_thickness": 25,
    "insulin": 80,
    "bmi": 28.5,
    "diabetes_pedigree": 0.5,
    "age": 35,
    "modelo": "random_forest"
  }'
```

### Ejemplo de Response

```json
{
  "success": true,
  "modelo": "random_forest",
  "prediccion": 0,
  "resultado": "Negativo (No Diabetes)",
  "probabilidad_no_diabetes": 75.5,
  "probabilidad_diabetes": 24.5
}
```

---

##  Comparación de Modelos

| Criterio | Regresión Logística | Árbol de Decisión | Random Forest |
|----------|---------------------|-------------------|---------------|
| **Accuracy** | ~75-78% | ~72-76% | ~76-80% |
| **Interpretabilidad** | Media | Alta | Baja |
| **Velocidad** | Rápido | Rápido | Medio |
| **Overfitting** | Bajo | Alto | Bajo |
| **Recomendado** | ✓ | - | ✓✓ |

---

##  Troubleshooting

### Error: "Modelo no encontrado"
- Ejecuta primero los notebooks para generar los modelos
- Verifica que los archivos `.pkl` existan en la carpeta `modelos/`

### Error: "Flask no instalado"
```bash
pip install flask flask-cors
```

### Error: "Port 5000 already in use"
```bash
# En Mac, desactivar AirPlay Receiver o cambiar el puerto
python app.py  # Modificar port=5001 en app.py
```

### La página no conecta con el servidor
1. Verifica que Flask esté corriendo
2. Revisa la consola del navegador (F12 > Console)
3. Verifica CORS está habilitado

---

##  Entregables

1.  **Notebooks de Entrenamiento** (`notebooks/`)
   - Preprocesamiento
   - Entrenamiento de 3 modelos
   - Evaluación (Accuracy + Matriz de Confusión)
   - Exportación de modelos

2.  **Modelos Exportados** (`modelos/`)
   - 3 modelos `.pkl`
   - 3 scalers `.pkl`

3.  **Aplicación Web** (`app_web/`)
   - API Flask
   - Interfaz HTML/CSS/JS
   - Formulario de predicción
   - Comparación de modelos

---

##  Autor

Proyecto desarrollado para el curso de Machine Learning - 2025

---

##  Referencias

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
