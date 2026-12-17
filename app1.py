from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model and label map
model = load_model("dog_breed_classifier_model.h5")
label_map = np.load("label_map.npy", allow_pickle=True).item()
labels = list(label_map.keys())
IMG_SIZE = (150, 150)

@app.route('/')
def home():
    return redirect(url_for('index'))

@app.route('/predict', methods=['GET', 'POST'])
def index():
    prediction = None
    img_path = None
    piechart_path = None
    breed_counts = {}
    total_count = 0
    image_predictions = []

    if request.method == 'POST':
        upload_type = request.form.get('upload_type')

        if not upload_type:
            return render_template('index.html',
                                   prediction=None,
                                   img_path=None,
                                   piechart_path=None,
                                   image_predictions=[],
                                   breed_counts={},
                                   total_count=0)

        # --- Single Image Prediction ---
        if upload_type == 'single' and 'single_image' in request.files and request.files['single_image'].filename != '':
            image = request.files['single_image']
            filename = secure_filename(str(uuid.uuid4()) + "_" + image.filename)
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image.save(img_path)

            img = load_img(img_path, target_size=IMG_SIZE)
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(img_array)
            prediction = labels[np.argmax(pred)]
            img_path = img_path.replace("\\", "/")

        # --- Folder of Images (Breed Distribution) ---
        elif upload_type == 'folder' and 'folder_images' in request.files:
            files = request.files.getlist('folder_images')

            for file in files:
                if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(file_path)

                    try:
                        img = load_img(file_path, target_size=IMG_SIZE)
                        img_array = img_to_array(img) / 255.0
                        img_array = np.expand_dims(img_array, axis=0)
                        pred = model.predict(img_array)
                        breed = labels[np.argmax(pred)]

                        # Store prediction for each image
                        image_predictions.append({
                            "path": file_path.replace("\\", "/"),
                            "breed": breed
                        })

                        breed_counts[breed] = breed_counts.get(breed, 0) + 1
                    except Exception as e:
                        print(f"Error processing {file.filename}: {e}")

            if breed_counts:
                total_count = sum(breed_counts.values())
                plt.figure(figsize=(6, 6))
                wedges, texts, autotexts = plt.pie(
                    breed_counts.values(),
                    labels=breed_counts.keys(),
                    autopct='%1.1f%%',
                    startangle=90
                )

                # Make outside labels white
                for text in texts:
                    text.set_color('white')
                    text.set_fontsize(12)

                # Make inside percentages white
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontsize(12)

                plt.axis('equal')
                chart_filename = f"piechart_{uuid.uuid4().hex}.png"
                piechart_path = os.path.join(app.config['UPLOAD_FOLDER'], chart_filename)
                plt.savefig(piechart_path, transparent=True)
                plt.close()
                piechart_path = piechart_path.replace("\\", "/")

    return render_template('index.html',
                           prediction=prediction,
                           img_path=img_path,
                           piechart_path=piechart_path,
                           image_predictions=image_predictions,
                           breed_counts=breed_counts,
                           total_count=total_count)

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True)
