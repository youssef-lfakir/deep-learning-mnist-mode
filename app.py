import tensorflow as tf
import numpy as np
import gradio as gr
from PIL import Image

# 1. Chargement dial l'Mokh
model = tf.keras.models.load_model("modele_mnist_v1.h5")

def reconnaitre_chiffre(image_data):
    try:
        if isinstance(image_data, dict):
            img = image_data['composite']
        else:
            img = image_data
            
        # Preprocessing l' format MNIST
        img_pil = Image.fromarray(img.astype('uint8')).convert('L')
        img_pil = img_pil.resize((28, 28))
        img_array = np.array(img_pil)
        
        # Inversion (Khet Byed foq fond K7el)
        if np.mean(img_array) > 127:
            img_array = 255.0 - img_array
            
        img_array = img_array / 255.0
        
        # Reshape l'IA
        try:
            img_final = img_array.reshape(1, 28, 28)
        except:
            img_final = img_array.reshape(1, 784)
            
        # 🚨 L'QALEB HNA: Predictions kamlin (Probabilités)
        predictions = model.predict(img_final)[0]
        
        # N-rj3ou dictionnaire fih {Raqm: I7timal}
        # { "0": 0.01, "1": 0.95, ... }
        res = {str(i): float(predictions[i]) for i in range(10)}
        return res
    
    except Exception as e:
        return {"Erreur": 1.0}

# 3. Design dial l'Interface (M-beddel bach y-werri les barres)
interface = gr.Interface(
    fn=reconnaitre_chiffre,
    inputs=gr.Sketchpad(label="Rsem hna l'Raqm", type="numpy"),
    outputs=gr.Label(num_top_classes=3, label="L'IA t-goul:"), # Top 3 dial les probabilités
    title="Mokh l'IA dial Youssef 🧠 v2.0",
    description="Rsem raqm w chouf les pourcentages (Confidence) dial l'IA!"
)

# had kat5ali kolchi yachof ae kihbas mali katfi pc awla coniction
interface.launch(share=True)