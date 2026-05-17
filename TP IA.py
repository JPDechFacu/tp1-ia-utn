import pandas as pd  
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# --- PUNTO 1: CARGA DE DATOS ---
train = pd.read_csv("i40_train_procesado.csv")
test = pd.read_csv("i40_test_procesado.csv")

X_train = train.drop('target', axis=1)
y_train = train['target']
X_test = test.drop('target', axis=1)
y_test = test['target']

# --- PUNTO 1 y 2: DISEÑO DEL MODELO Y AJUSTE DE HIPERPARÁMETROS ---
def build_model(learning_rate=0.001, dropout_rate=0.2):
    model = Sequential()
    
    # Capa de entrada (8 variables) y Primera capa oculta
    model.add(Dense(16, activation='relu', input_shape=(X_train.shape[1],)))
    model.add(Dropout(dropout_rate)) # Regularización para evitar Overfitting
    
    # Segunda capa oculta
    model.add(Dense(8, activation='relu'))
    
    # Capa de salida (1 neurona, activación sigmoide para binario)
    model.add(Dense(1, activation='sigmoid'))
    
    # Compilación con optimizador Adam y loss binary_crossentropy
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

# Instanciamos el modelo con los hiperparámetros elegidos
model = build_model(learning_rate=0.001, dropout_rate=0.2)

# Entrenamiento del modelo (Epochs y Batch Size)
history = model.fit(
    X_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_split=0.2, # Usamos 20% de los datos de train para validar por época
    verbose=1
)

# --- PUNTO 3: EVALUACIÓN DEL MODELO ---
# 1. Gráficas de aprendizaje
plt.figure(figsize=(12, 4))

# Gráfico de Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Épocas')
plt.ylabel('Pérdida (Loss)')
plt.legend()
plt.title('Curva de Pérdida')

# Gráfico de Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Épocas')
plt.ylabel('Precisión (Accuracy)')
plt.legend()
plt.title('Curva de Precisión')

plt.tight_layout()
plt.show()

# 2. Métricas de evaluación
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int) # Umbral de 0.5 para clasificar

print("--- MÉTRICAS EN EL CONJUNTO DE TEST ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"AUC-ROC:   {roc_auc_score(y_test, y_pred_prob):.4f}")