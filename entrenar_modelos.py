"""
Script para entrenar todos los modelos de forma automatizada.
Ejecuta el preprocesamiento, entrenamiento y exportación de los 3 modelos.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuración
DATA_PATH = 'diabetes.csv'
MODELOS_DIR = 'modelos'

def cargar_y_limpiar_datos():
    """Carga el dataset y realiza la limpieza de datos."""
    print("=" * 60)
    print("📊 CARGANDO Y LIMPIANDO DATOS")
    print("=" * 60)
    
    # Cargar datos
    datos = pd.read_csv(DATA_PATH)
    print(f"✅ Dataset cargado: {datos.shape[0]} filas x {datos.shape[1]} columnas")
    
    # Columnas con valores 0 que son errores
    columnas_con_errores = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Reemplazar 0 por NaN
    for col in columnas_con_errores:
        ceros_antes = (datos[col] == 0).sum()
        datos[col] = datos[col].replace(0, np.nan)
        promedio = datos[col].mean()
        datos[col].fillna(promedio, inplace=True)
        print(f"   {col}: {ceros_antes} ceros reemplazados con promedio {promedio:.2f}")
    
    print("✅ Limpieza de datos completada\n")
    return datos

def preprocesar_datos(datos):
    """Separa características, divide en train/test y aplica StandardScaler."""
    print("=" * 60)
    print("🔄 PREPROCESANDO DATOS")
    print("=" * 60)
    
    # Separar X e y
    X = datos.drop(['Outcome'], axis=1)
    y = datos['Outcome']
    print(f"   Características (X): {X.shape}")
    print(f"   Etiquetas (y): {y.shape}")
    
    # División train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   Train: {X_train.shape[0]} muestras")
    print(f"   Test: {X_test.shape[0]} muestras")
    
    # Normalización
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✅ Normalización completada\n")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()

def entrenar_regresion_logistica(X_train, X_test, y_train, y_test, scaler):
    """Entrena y exporta el modelo de Regresión Logística."""
    print("=" * 60)
    print("📈 ENTRENANDO REGRESIÓN LOGÍSTICA")
    print("=" * 60)
    
    modelo = LogisticRegression(max_iter=1000, random_state=42)
    modelo.fit(X_train, y_train)
    
    # Evaluación
    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy*100:.2f}%")
    
    mc = confusion_matrix(y_test, y_pred)
    print(f"   Matriz de Confusión:")
    print(f"      TN={mc[0,0]}, FP={mc[0,1]}")
    print(f"      FN={mc[1,0]}, TP={mc[1,1]}")
    
    # Exportar
    joblib.dump(modelo, f'{MODELOS_DIR}/modelo_regresion_logistica.pkl')
    joblib.dump(scaler, f'{MODELOS_DIR}/scaler_regresion_logistica.pkl')
    print("✅ Modelo exportado\n")
    
    return accuracy

def entrenar_arbol_decision(X_train, X_test, y_train, y_test, scaler):
    """Entrena y exporta el modelo de Árbol de Decisión."""
    print("=" * 60)
    print("🌳 ENTRENANDO ÁRBOL DE DECISIÓN")
    print("=" * 60)
    
    modelo = DecisionTreeClassifier(max_depth=5, random_state=42)
    modelo.fit(X_train, y_train)
    
    # Evaluación
    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy*100:.2f}%")
    
    mc = confusion_matrix(y_test, y_pred)
    print(f"   Matriz de Confusión:")
    print(f"      TN={mc[0,0]}, FP={mc[0,1]}")
    print(f"      FN={mc[1,0]}, TP={mc[1,1]}")
    
    # Exportar
    joblib.dump(modelo, f'{MODELOS_DIR}/modelo_arbol_decision.pkl')
    joblib.dump(scaler, f'{MODELOS_DIR}/scaler_arbol_decision.pkl')
    print("✅ Modelo exportado\n")
    
    return accuracy

def entrenar_random_forest(X_train, X_test, y_train, y_test, scaler):
    """Entrena y exporta el modelo de Random Forest."""
    print("=" * 60)
    print("🌲 ENTRENANDO RANDOM FOREST")
    print("=" * 60)
    
    modelo = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    modelo.fit(X_train, y_train)
    
    # Evaluación
    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy*100:.2f}%")
    
    mc = confusion_matrix(y_test, y_pred)
    print(f"   Matriz de Confusión:")
    print(f"      TN={mc[0,0]}, FP={mc[0,1]}")
    print(f"      FN={mc[1,0]}, TP={mc[1,1]}")
    
    # Exportar
    joblib.dump(modelo, f'{MODELOS_DIR}/modelo_random_forest.pkl')
    joblib.dump(scaler, f'{MODELOS_DIR}/scaler_random_forest.pkl')
    print("✅ Modelo exportado\n")
    
    return accuracy

def main():
    print("\n" + "=" * 60)
    print("🏥 SISTEMA DE PREDICCIÓN DE DIABETES")
    print("   Entrenamiento Automatizado de Modelos")
    print("=" * 60 + "\n")
    
    # Crear directorio de modelos si no existe
    os.makedirs(MODELOS_DIR, exist_ok=True)
    
    # Cargar y limpiar datos
    datos = cargar_y_limpiar_datos()
    
    # Preprocesar
    X_train, X_test, y_train, y_test, scaler, columnas = preprocesar_datos(datos)
    
    # Entrenar modelos
    resultados = {}
    resultados['Regresión Logística'] = entrenar_regresion_logistica(X_train, X_test, y_train, y_test, scaler)
    resultados['Árbol de Decisión'] = entrenar_arbol_decision(X_train, X_test, y_train, y_test, scaler)
    resultados['Random Forest'] = entrenar_random_forest(X_train, X_test, y_train, y_test, scaler)
    
    # Resumen
    print("=" * 60)
    print("📊 RESUMEN DE RESULTADOS")
    print("=" * 60)
    print("\n   TABLA COMPARATIVA DE ACCURACY:")
    print("   " + "-" * 40)
    for modelo, acc in resultados.items():
        print(f"   | {modelo:25} | {acc*100:6.2f}% |")
    print("   " + "-" * 40)
    
    mejor_modelo = max(resultados, key=resultados.get)
    print(f"\n   🏆 MEJOR MODELO: {mejor_modelo} ({resultados[mejor_modelo]*100:.2f}%)")
    
    print("\n   📁 ARCHIVOS GENERADOS:")
    for archivo in os.listdir(MODELOS_DIR):
        tamaño = os.path.getsize(f'{MODELOS_DIR}/{archivo}')
        print(f"      ✅ {archivo} ({tamaño} bytes)")
    
    print("\n" + "=" * 60)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("   Ahora puede ejecutar la aplicación web:")
    print("   $ cd app_web && python app.py")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()
