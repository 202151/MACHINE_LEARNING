/**
 * DiabetesML - Sistema de Predicción de Diabetes
 * JavaScript para la aplicación web
 */

// ==================== Configuración ====================
const API_BASE_URL = 'http://localhost:5000/api';

// ==================== Estado de la Aplicación ====================
const appState = {
    serverOnline: false,
    modelosDisponibles: [],
    ultimaPrediccion: null
};

// ==================== Elementos del DOM ====================
const DOM = {
    serverStatus: document.getElementById('serverStatus'),
    statusDot: null,
    statusText: null,
    predictionForm: document.getElementById('predictionForm'),
    predictBtn: document.getElementById('predictBtn'),
    compareBtn: document.getElementById('compareBtn'),
    resultsPlaceholder: document.getElementById('resultsPlaceholder'),
    resultsContent: document.getElementById('resultsContent'),
    singleResult: document.getElementById('singleResult'),
    comparisonResults: document.getElementById('comparisonResults'),
    loadingOverlay: document.getElementById('loadingOverlay')
};

// Inicializar elementos del estado del servidor
DOM.statusDot = DOM.serverStatus.querySelector('.status-dot');
DOM.statusText = DOM.serverStatus.querySelector('.status-text');

// ==================== Inicialización ====================
document.addEventListener('DOMContentLoaded', () => {
    initApp();
});

async function initApp() {
    console.log('🚀 Iniciando DiabetesML...');

    // Verificar conexión con el servidor
    await checkServerStatus();

    // Configurar event listeners
    setupEventListeners();

    // Verificar estado cada 30 segundos
    setInterval(checkServerStatus, 30000);

    // Navegación suave
    setupSmoothScrolling();
}

// ==================== Verificar Estado del Servidor ====================
async function checkServerStatus() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`, {
            method: 'GET',
            headers: { 'Content-Type': 'application/json' }
        });

        if (response.ok) {
            const data = await response.json();
            appState.serverOnline = true;
            appState.modelosDisponibles = data.modelos_disponibles || [];
            updateServerStatus(true, `${data.modelos_cargados} modelos`);
            console.log('✅ Servidor conectado:', data);
        } else {
            throw new Error('Respuesta no válida');
        }
    } catch (error) {
        appState.serverOnline = false;
        updateServerStatus(false, 'Desconectado');
        console.warn('⚠️ Servidor no disponible:', error.message);
    }
}

function updateServerStatus(online, text) {
    DOM.statusDot.classList.toggle('online', online);
    DOM.statusDot.classList.toggle('offline', !online);
    DOM.statusText.textContent = text;
}

// ==================== Event Listeners ====================
function setupEventListeners() {
    // Formulario de predicción
    DOM.predictionForm.addEventListener('submit', handlePrediction);

    // Botón de comparación
    DOM.compareBtn.addEventListener('click', handleComparison);

    // Validación de inputs en tiempo real
    const inputs = DOM.predictionForm.querySelectorAll('input[type="number"]');
    inputs.forEach(input => {
        input.addEventListener('input', validateInput);
    });
}

function validateInput(event) {
    const input = event.target;
    const value = parseFloat(input.value);
    const min = parseFloat(input.min);
    const max = parseFloat(input.max);

    if (value < min) input.value = min;
    if (value > max) input.value = max;
}

// ==================== Predicción Individual ====================
async function handlePrediction(event) {
    event.preventDefault();

    if (!appState.serverOnline) {
        showError('El servidor no está disponible. Por favor, inicie el servidor Flask.');
        return;
    }

    const formData = getFormData();
    const modelo = document.querySelector('input[name="modelo"]:checked').value;

    showLoading(true);

    try {
        const response = await fetch(`${API_BASE_URL}/predecir`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...formData, modelo })
        });

        const data = await response.json();

        if (data.success) {
            displaySingleResult(data);
            appState.ultimaPrediccion = data;
        } else {
            showError(data.error || 'Error al realizar la predicción');
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Error de conexión con el servidor');
    } finally {
        showLoading(false);
    }
}

// ==================== Comparación de Modelos ====================
async function handleComparison(event) {
    event.preventDefault();

    if (!appState.serverOnline) {
        showError('El servidor no está disponible. Por favor, inicie el servidor Flask.');
        return;
    }

    const formData = getFormData();

    showLoading(true);

    try {
        const response = await fetch(`${API_BASE_URL}/predecir_todos`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });

        const data = await response.json();

        if (data.success) {
            displayComparisonResults(data.resultados);
        } else {
            showError(data.error || 'Error al realizar la comparación');
        }
    } catch (error) {
        console.error('Error:', error);
        showError('Error de conexión con el servidor');
    } finally {
        showLoading(false);
    }
}

// ==================== Obtener Datos del Formulario ====================
function getFormData() {
    return {
        pregnancies: parseFloat(document.getElementById('pregnancies').value),
        glucose: parseFloat(document.getElementById('glucose').value),
        blood_pressure: parseFloat(document.getElementById('blood_pressure').value),
        skin_thickness: parseFloat(document.getElementById('skin_thickness').value),
        insulin: parseFloat(document.getElementById('insulin').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        diabetes_pedigree: parseFloat(document.getElementById('diabetes_pedigree').value),
        age: parseFloat(document.getElementById('age').value)
    };
}

// ==================== Mostrar Resultado Individual ====================
function displaySingleResult(data) {
    const resultBadge = document.getElementById('resultBadge');
    const resultModel = document.getElementById('resultModel');
    const probNoDiabetes = document.getElementById('probNoDiabetes');
    const probDiabetes = document.getElementById('probDiabetes');
    const probBarNoDiabetes = document.getElementById('probBarNoDiabetes');
    const probBarDiabetes = document.getElementById('probBarDiabetes');

    // Configurar badge de resultado
    const isPositive = data.prediccion === 1;
    resultBadge.className = `result-badge ${isPositive ? 'positive' : 'negative'}`;
    resultBadge.innerHTML = `
        <span class="badge-icon">${isPositive ? '⚠️' : '✅'}</span>
        <span class="badge-text">${data.resultado}</span>
    `;

    // Modelo utilizado
    const modelNames = {
        'regresion_logistica': 'Regresión Logística',
        'arbol_decision': 'Árbol de Decisión',
        'random_forest': 'Random Forest'
    };
    resultModel.textContent = `Modelo: ${modelNames[data.modelo] || data.modelo}`;

    // Probabilidades
    probNoDiabetes.textContent = `${data.probabilidad_no_diabetes}%`;
    probDiabetes.textContent = `${data.probabilidad_diabetes}%`;

    // Animar barras de probabilidad
    setTimeout(() => {
        probBarNoDiabetes.style.width = `${data.probabilidad_no_diabetes}%`;
        probBarDiabetes.style.width = `${data.probabilidad_diabetes}%`;
    }, 100);

    // Mostrar resultados
    DOM.resultsPlaceholder.style.display = 'none';
    DOM.resultsContent.style.display = 'block';
    DOM.singleResult.style.display = 'block';
    DOM.comparisonResults.style.display = 'none';

    // Scroll suave a los resultados
    scrollToElement(DOM.resultsContent);
}

// ==================== Mostrar Resultados de Comparación ====================
function displayComparisonResults(resultados) {
    const comparisonGrid = document.getElementById('comparisonGrid');

    const modelClasses = {
        'regresion_logistica': 'lr',
        'arbol_decision': 'dt',
        'random_forest': 'rf'
    };

    const modelLabels = {
        'regresion_logistica': 'RL',
        'arbol_decision': 'DT',
        'random_forest': 'RF'
    };

    let html = '';

    resultados.forEach(resultado => {
        const modelClass = modelClasses[resultado.modelo_id] || '';
        const modelLabel = modelLabels[resultado.modelo_id] || resultado.modelo_id;
        const isPositive = resultado.prediccion === 1;

        html += `
            <div class="comparison-item ${modelClass}">
                <div class="comparison-model-icon">${modelLabel}</div>
                <div class="comparison-info">
                    <div class="comparison-model-name">${resultado.modelo_nombre}</div>
                    <div class="comparison-prob">
                        Probabilidad Diabetes: ${resultado.probabilidad_diabetes}%
                    </div>
                </div>
                <div class="comparison-result ${isPositive ? 'positive' : 'negative'}">
                    ${resultado.resultado}
                </div>
            </div>
        `;
    });

    comparisonGrid.innerHTML = html;

    // Mostrar resultados
    DOM.resultsPlaceholder.style.display = 'none';
    DOM.resultsContent.style.display = 'block';
    DOM.singleResult.style.display = 'none';
    DOM.comparisonResults.style.display = 'block';

    // Scroll suave a los resultados
    scrollToElement(DOM.resultsContent);
}

// ==================== Utilidades ====================
function showLoading(show) {
    DOM.loadingOverlay.classList.toggle('active', show);
}

function showError(message) {
    // Crear toast de error
    const toast = document.createElement('div');
    toast.className = 'error-toast';
    toast.innerHTML = `
        <span class="toast-icon">⚠️</span>
        <span class="toast-message">${message}</span>
    `;

    // Estilos inline para el toast
    Object.assign(toast.style, {
        position: 'fixed',
        bottom: '20px',
        right: '20px',
        padding: '16px 24px',
        background: 'rgba(239, 68, 68, 0.9)',
        color: 'white',
        borderRadius: '12px',
        display: 'flex',
        alignItems: 'center',
        gap: '12px',
        zIndex: '10000',
        animation: 'slideIn 0.3s ease',
        backdropFilter: 'blur(10px)',
        boxShadow: '0 10px 40px rgba(239, 68, 68, 0.3)'
    });

    // Agregar estilos de animación
    const style = document.createElement('style');
    style.textContent = `
        @keyframes slideIn {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
        @keyframes slideOut {
            from { transform: translateX(0); opacity: 1; }
            to { transform: translateX(100%); opacity: 0; }
        }
    `;
    document.head.appendChild(style);

    document.body.appendChild(toast);

    // Remover después de 4 segundos
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            toast.remove();
            style.remove();
        }, 300);
    }, 4000);
}

function scrollToElement(element) {
    setTimeout(() => {
        element.scrollIntoView({
            behavior: 'smooth',
            block: 'center'
        });
    }, 100);
}

function setupSmoothScrolling() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });

                // Actualizar clase activa en navegación
                document.querySelectorAll('.nav-link').forEach(link => {
                    link.classList.remove('active');
                });
                this.classList.add('active');
            }
        });
    });

    // Actualizar navegación activa al hacer scroll
    const sections = document.querySelectorAll('section[id]');
    const navLinks = document.querySelectorAll('.nav-link');

    window.addEventListener('scroll', () => {
        let current = '';

        sections.forEach(section => {
            const sectionTop = section.offsetTop - 100;
            const sectionHeight = section.offsetHeight;

            if (scrollY >= sectionTop && scrollY < sectionTop + sectionHeight) {
                current = section.getAttribute('id');
            }
        });

        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${current}`) {
                link.classList.add('active');
            }
        });
    });
}

// ==================== Datos de Prueba ====================
// Función para cargar datos de prueba predefinidos
function loadTestData(testCase) {
    const testCases = {
        // Caso con alta probabilidad de diabetes
        diabetico: {
            pregnancies: 6,
            glucose: 168,
            blood_pressure: 74,
            skin_thickness: 35,
            insulin: 0,
            bmi: 38.0,
            diabetes_pedigree: 0.537,
            age: 50
        },
        // Caso con baja probabilidad de diabetes
        saludable: {
            pregnancies: 1,
            glucose: 85,
            blood_pressure: 66,
            skin_thickness: 29,
            insulin: 0,
            bmi: 26.6,
            diabetes_pedigree: 0.351,
            age: 31
        },
        // Caso límite
        limite: {
            pregnancies: 3,
            glucose: 126,
            blood_pressure: 88,
            skin_thickness: 41,
            insulin: 235,
            bmi: 32.5,
            diabetes_pedigree: 0.704,
            age: 27
        }
    };

    const data = testCases[testCase];
    if (data) {
        document.getElementById('pregnancies').value = data.pregnancies;
        document.getElementById('glucose').value = data.glucose;
        document.getElementById('blood_pressure').value = data.blood_pressure;
        document.getElementById('skin_thickness').value = data.skin_thickness;
        document.getElementById('insulin').value = data.insulin;
        document.getElementById('bmi').value = data.bmi;
        document.getElementById('diabetes_pedigree').value = data.diabetes_pedigree;
        document.getElementById('age').value = data.age;

        console.log(`📋 Datos de prueba cargados: ${testCase}`);
    }
}

// Exponer función globalmente para pruebas desde la consola
window.loadTestData = loadTestData;
window.appState = appState;

console.log('💡 Tip: Usa loadTestData("diabetico"), loadTestData("saludable") o loadTestData("limite") para cargar datos de prueba');
