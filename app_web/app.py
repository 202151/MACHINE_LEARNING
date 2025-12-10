"""
API Flask para el Sistema de Predicción de Diabetes
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder='.')
CORS(app)

# Directorio donde se guardan los modelos
MODELOS_DIR = '../modelos'

# Diccionario para almacenar los modelos cargados
modelos = {}
scalers = {}

def cargar_modelos():
    """Carga todos los modelos y scalers disponibles."""
    global modelos, scalers
    
    modelos_disponibles = {
        'regresion_logistica': {
            'modelo': 'modelo_regresion_logistica.pkl',
            'scaler': 'scaler_regresion_logistica.pkl',
            'nombre': 'Regresión Logística'
        },
        'arbol_decision': {
            'modelo': 'modelo_arbol_decision.pkl',
            'scaler': 'scaler_arbol_decision.pkl',
            'nombre': 'Árbol de Decisión'
        },
        'random_forest': {
            'modelo': 'modelo_random_forest.pkl',
            'scaler': 'scaler_random_forest.pkl',
            'nombre': 'Random Forest'
        }
    }
    
    for key, config in modelos_disponibles.items():
        modelo_path = os.path.join(MODELOS_DIR, config['modelo'])
        scaler_path = os.path.join(MODELOS_DIR, config['scaler'])
        
        if os.path.exists(modelo_path) and os.path.exists(scaler_path):
            try:
                modelos[key] = joblib.load(modelo_path)
                scalers[key] = joblib.load(scaler_path)
                print(f" {config['nombre']} cargado correctamente")
            except Exception as e:
                print(f"Error al cargar {config['nombre']}: {str(e)}")
        else:
            print(f" {config['nombre']} no encontrado. Ejecute primero los notebooks de entrenamiento.")

@app.route('/')
def index():
    """Sirve la página principal."""
    return send_from_directory('.', 'index.html')

@app.route('/css/<path:filename>')
def serve_css(filename):
    """Sirve archivos CSS."""
    return send_from_directory('css', filename)

@app.route('/js/<path:filename>')
def serve_js(filename):
    """Sirve archivos JavaScript."""
    return send_from_directory('js', filename)

@app.route('/api/modelos', methods=['GET'])
def obtener_modelos():
    """Retorna la lista de modelos disponibles."""
    modelos_info = []
    
    nombres = {
        'regresion_logistica': 'Regresión Logística',
        'arbol_decision': 'Árbol de Decisión',
        'random_forest': 'Random Forest'
    }
    
    for key in modelos.keys():
        modelos_info.append({
            'id': key,
            'nombre': nombres.get(key, key),
            'disponible': True
        })
    
    return jsonify({
        'success': True,
        'modelos': modelos_info,
        'total': len(modelos_info)
    })

@app.route('/api/predecir', methods=['POST'])
def predecir():
    """Realiza una predicción con el modelo especificado."""
    try:
        data = request.get_json()
        
        # Validar datos requeridos
        campos_requeridos = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 
                            'insulin', 'bmi', 'diabetes_pedigree', 'age', 'modelo']
        
        for campo in campos_requeridos:
            if campo not in data:
                return jsonify({
                    'success': False,
                    'error': f'Campo requerido: {campo}'
                }), 400
        
        modelo_id = data['modelo']
        
        if modelo_id not in modelos:
            return jsonify({
                'success': False,
                'error': f'Modelo no disponible: {modelo_id}'
            }), 400
        
        # Crear array con los datos del paciente
        datos_paciente = np.array([[
            float(data['pregnancies']),
            float(data['glucose']),
            float(data['blood_pressure']),
            float(data['skin_thickness']),
            float(data['insulin']),
            float(data['bmi']),
            float(data['diabetes_pedigree']),
            float(data['age'])
        ]])
        
        # Escalar los datos
        datos_escalados = scalers[modelo_id].transform(datos_paciente)
        
        # Realizar predicción
        prediccion = modelos[modelo_id].predict(datos_escalados)[0]
        probabilidad = modelos[modelo_id].predict_proba(datos_escalados)[0]
        
        return jsonify({
            'success': True,
            'modelo': modelo_id,
            'prediccion': int(prediccion),
            'resultado': 'Positivo (Diabetes)' if prediccion == 1 else 'Negativo (No Diabetes)',
            'probabilidad_no_diabetes': round(probabilidad[0] * 100, 2),
            'probabilidad_diabetes': round(probabilidad[1] * 100, 2)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predecir_todos', methods=['POST'])
def predecir_todos():
    """Realiza predicciones con todos los modelos disponibles."""
    try:
        data = request.get_json()
        
        # Validar datos requeridos
        campos_requeridos = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 
                            'insulin', 'bmi', 'diabetes_pedigree', 'age']
        
        for campo in campos_requeridos:
            if campo not in data:
                return jsonify({
                    'success': False,
                    'error': f'Campo requerido: {campo}'
                }), 400
        
        # Crear array con los datos del paciente
        datos_paciente = np.array([[
            float(data['pregnancies']),
            float(data['glucose']),
            float(data['blood_pressure']),
            float(data['skin_thickness']),
            float(data['insulin']),
            float(data['bmi']),
            float(data['diabetes_pedigree']),
            float(data['age'])
        ]])
        
        resultados = []
        nombres = {
            'regresion_logistica': 'Regresión Logística',
            'arbol_decision': 'Árbol de Decisión',
            'random_forest': 'Random Forest'
        }
        
        for modelo_id, modelo in modelos.items():
            # Escalar los datos
            datos_escalados = scalers[modelo_id].transform(datos_paciente)
            
            # Realizar predicción
            prediccion = modelo.predict(datos_escalados)[0]
            probabilidad = modelo.predict_proba(datos_escalados)[0]
            
            resultados.append({
                'modelo_id': modelo_id,
                'modelo_nombre': nombres.get(modelo_id, modelo_id),
                'prediccion': int(prediccion),
                'resultado': 'Positivo' if prediccion == 1 else 'Negativo',
                'probabilidad_no_diabetes': round(probabilidad[0] * 100, 2),
                'probabilidad_diabetes': round(probabilidad[1] * 100, 2)
            })
        
        return jsonify({
            'success': True,
            'resultados': resultados,
            'datos_paciente': {
                'pregnancies': data['pregnancies'],
                'glucose': data['glucose'],
                'blood_pressure': data['blood_pressure'],
                'skin_thickness': data['skin_thickness'],
                'insulin': data['insulin'],
                'bmi': data['bmi'],
                'diabetes_pedigree': data['diabetes_pedigree'],
                'age': data['age']
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Verifica el estado del servidor."""
    return jsonify({
        'status': 'ok',
        'modelos_cargados': len(modelos),
        'modelos_disponibles': list(modelos.keys())
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("SISTEMA DE PREDICCIÓN DE DIABETES")
    print("="*60)
    print("\n Cargando modelos...")
    cargar_modelos()
    print(f"\n {len(modelos)} modelos cargados")
    print("\n Iniciando servidor...")
    print("URL: http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)
