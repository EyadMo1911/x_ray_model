# ===================== [1. Import Libraries] =====================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, Label, Button, Frame
from PIL import Image, ImageTk

# ===================== [2. Paths] =====================
model_path = "medical_diagnosis_model.h5"
train_dir = r"D:\disk\rarer\xray_images"
valid_dir = r"C:\Users\HP\Desktop\valid"

# ===================== [3. Load or Train Model] =====================
if not os.path.exists(model_path):
    print("🔧 Training model for the first time...")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    valid_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical'
    )

    valid_generator = valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical'
    )

    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(4, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

    model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        epochs=50,
        validation_data=valid_generator,
        validation_steps=valid_generator.samples // valid_generator.batch_size
    )

    model.save(model_path)
    print("✅ Model trained and saved.")
else:
    print("✅ Loading pre-trained model...")
    model = load_model(model_path)

# ===================== [4. Diagnosis Recommendations] =====================
recommendations = {
    "covid": {
        "drugs": ["Antiviral medications", "Anti-inflammatory drugs"],
        "doctor": "Dr. Ahmed Abdallah – Respiratory Specialist"
    },
    "Lung_Opacity": {
        "drugs": ["Pain relievers", "Anti-inflammatory drugs"],
        "doctor": "Dr. Mohamed Ali – Pulmonologist"
    },
    "Normal": {
        "drugs": ["No medication needed"],
        "doctor": "No doctor required"
    },
    "Viral_Pneumonia": {
        "drugs": ["Antibiotics", "Fever reducers"],
        "doctor": "Dr. Hala Mostafa – Respiratory Specialist"
    }
}

classes = ['covid', 'Lung_Opacity', 'Normal', 'Viral_Pneumonia']

# ===================== [5. Diagnosis Function] =====================
def diagnose_image(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    disease = classes[predicted_index]
    result = {
        "image_path": image_path,
        "disease": disease,
        "drugs": recommendations[disease]["drugs"],
        "doctor": recommendations[disease]["doctor"]
    }
    return result

# ===================== [6. Image Upload & Result Display] =====================
def choose_and_display():
    file_path = filedialog.askopenfilename(title="Select X-ray Image", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    if file_path:
        result = diagnose_image(file_path)

        img = Image.open(file_path)
        img = img.resize((250, 250))
        photo = ImageTk.PhotoImage(img)
        image_label.config(image=photo)
        image_label.image = photo

        result_text = f"""
📁 File: {os.path.basename(result['image_path'])}
🩺 Diagnosis: {result['disease']}
💊 Recommended Drugs: {', '.join(result['drugs'])}
👨‍⚕️ Suggested Doctor: {result['doctor']}
        """
        result_label.config(text=result_text, justify="left", anchor="w", bg="#f9f9f9")

# ===================== [7. GUI Design] =====================
window = tk.Tk()
window.title("🩻 AI Chest X-ray Diagnosis System")
window.geometry("800x800")
window.configure(bg="#f0f4f8")

# Header Title
title_label = Label(
    window,
    text="🧠 AI-Based Chest X-ray Diagnosis Platform",
    font=("Helvetica", 20, "bold"),
    fg="#0a3d62",
    bg="#f0f4f8"
)
title_label.pack(pady=20)

# Upload Button
select_button = Button(
    window,
    text="📤 Upload X-ray Image",
    command=choose_and_display,
    font=("Helvetica", 14, "bold"),
    bg="#1e90ff",
    fg="white",
    activebackground="#3742fa",
    relief="raised",
    padx=25,
    pady=12,
    bd=4
)
select_button.pack(pady=15)

# Image Display Frame
image_frame = Frame(window, bg="#f0f4f8")
image_frame.pack(pady=10)
image_label = Label(image_frame, bg="#f0f4f8")
image_label.pack()

# Diagnosis Result Box
result_label = Label(
    window,
    text="",
    font=("Helvetica", 13),
    bg="#f9f9f9",
    fg="#333333",
    justify="left",
    anchor="nw",
    bd=4,
    relief="groove",
    width=75,
    height=10,
    padx=10,
    pady=10
)
result_label.pack(pady=25)

# Footer
footer = Label(
    window,
    text="© 2025 Medical AI Team | Powered by Deep Learning",
    font=("Helvetica", 10),
    bg="#f0f4f8",
    fg="#7f8c8d"
)
footer.pack(side="bottom", pady=10)

# Launch the app
window.mainloop()
