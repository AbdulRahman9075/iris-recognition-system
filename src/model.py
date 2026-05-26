import os
import json
import numpy as np
import random
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf

from keras.models import Model
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Lambda, GlobalAveragePooling2D, BatchNormalization, Dropout, RandomBrightness, RandomContrast
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from keras.utils import register_keras_serializable


MODEL_DIR = "src/models"
EMBEDDINGS_DIR = "embeddings"
PROCESSED_DIR = "data/processed"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

@register_keras_serializable()
def euclidean_distance(vectors):
    
    x, y = vectors
    return tf.sqrt(tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True))

@register_keras_serializable()
def l2_normalize(x):
    
    return tf.math.l2_normalize(x, axis=1)

def normalize_image(image):
   
    return image / 255.0

def load_processed_dataset(processed_dir=PROCESSED_DIR):
   
    X = []
    y = []
    label_map = {}
    label_counter = 0

    if not os.path.exists(processed_dir):
        print(f"Directory not found: {processed_dir}")
        return np.array([]), np.array([]), {}

    person_dirs = [d for d in os.listdir(processed_dir) 
                   if os.path.isdir(os.path.join(processed_dir, d))]
    
    if not person_dirs:
        print(f"No person directories found in {processed_dir}")
        return np.array([]), np.array([]), {}
    
    print(f"Found {len(person_dirs)} person directories")
    
    for person_name in person_dirs:
        person_path = os.path.join(processed_dir, person_name)
        if os.path.isdir(person_path):
            person_images = [f for f in os.listdir(person_path) 
                             if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            if not person_images:
                print(f"No images found for {person_name}")
                continue
                
            print(f"Loading {len(person_images)} images for {person_name}")
            label_map[str(label_counter)] = person_name
            
            for img_name in person_images:
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    print(f"Failed to load image: {img_path}")
                    continue
                img = normalize_image(img)
                X.append(img)
                y.append(label_counter)
            label_counter += 1


    label_map_path = os.path.join(EMBEDDINGS_DIR, "label_map.json")
    with open(label_map_path, "w") as f:
        json.dump(label_map, f)
    print(f"Saved label map to {label_map_path}")

    if not X:
        print("No valid images found")
        return np.array([]), np.array([]), {}
        
    X = np.array(X).reshape(-1, 128, 128, 1)
    y = np.array(y)
    print(f"Dataset loaded: {X.shape[0]} images, {len(label_map)} classes")
    return X, y, label_map

def build_base_network(input_shape=(128, 128, 1)):

    inputs = Input(shape=input_shape)

    x = RandomBrightness(factor=0.2)(inputs)
    x = RandomContrast(factor=0.2)(x)

    # Block 1:texture features
    x = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    # Block 2:iris pattern
    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    # Block 3:identity features
    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    # GAP
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation=None)(x)

    # L2 normalization
    x = Lambda(l2_normalize)(x)
    return Model(inputs, x, name="base_network")

@register_keras_serializable()
def contrastive_loss(y_true, y_pred):
    margin = 2.0
    square_pred   = tf.square(y_pred)
    margin_square = tf.square(tf.maximum(margin - y_pred, 0))
    return tf.reduce_mean(y_true * square_pred + (1 - y_true) * margin_square)

def create_pairs(X, y, negatives_per_positive=3):
    pairs_A, pairs_B, labels = [], [], []

    y = np.array(y)
    unique_classes = np.unique(y)

    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 classes to create pairs")

    class_indices = {cls: np.where(y == cls)[0] for cls in unique_classes}

    for class_id in unique_classes:
        indices = list(class_indices[class_id])
        if len(indices) < 2:
            print(f"Skipping class {class_id} — only {len(indices)} sample")
            continue

        other_classes = [c for c in unique_classes if c != class_id]
        if not other_classes:
            continue

        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pairs_A.append(X[indices[i]])
                pairs_B.append(X[indices[j]])
                labels.append(1)

                for _ in range(negatives_per_positive):
                    neg_class = random.choice(other_classes)
                    neg_idx   = random.choice(list(class_indices[neg_class]))
                    pairs_A.append(X[indices[i]])
                    pairs_B.append(X[neg_idx])
                    labels.append(0)

    pairs_A = np.array(pairs_A)
    pairs_B = np.array(pairs_B)
    labels  = np.array(labels, dtype="float32")

    shuffle_idx = np.random.permutation(len(labels))
    pairs_A = pairs_A[shuffle_idx]
    pairs_B = pairs_B[shuffle_idx]
    labels  = labels[shuffle_idx]

    n_pos = int(np.sum(labels))
    n_neg = len(labels) - n_pos
    print(f"Created {len(labels)} pairs: {n_pos} positive + {n_neg} negative (ratio 1:{negatives_per_positive})")
    return [pairs_A, pairs_B], labels

def save_embeddings(base_network, X, y, label_map, output_path=os.path.join(EMBEDDINGS_DIR, "embeddings.npz")):

    if len(X) == 0:
        print("No data to create embeddings from")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Generating embeddings for {len(X)} images...")
    all_embeddings = base_network.predict(X, verbose=1)

    unique_labels   = np.unique(y)
    avg_embeddings  = []
    avg_labels      = []

    for label in unique_labels:
        mask            = (y == label)
        person_embs     = all_embeddings[mask]
        avg_emb         = person_embs.mean(axis=0)
        avg_embeddings.append(avg_emb)
        avg_labels.append(label)

    avg_embeddings = np.array(avg_embeddings)
    avg_labels     = np.array(avg_labels)

    np.savez(output_path, embeddings=avg_embeddings, labels=avg_labels)

    label_map_path = os.path.join(EMBEDDINGS_DIR, "label_map.json")
    with open(label_map_path, "w") as f:
        json.dump(label_map, f)

    print(f"Saved {len(avg_embeddings)} averaged embeddings (1 per person) to {output_path}")
    print(f"Saved label map to {label_map_path}")

def train_model():
    print("Loading dataset...")
    X, y, label_map = load_processed_dataset(PROCESSED_DIR)

    if len(X) == 0:
        print("No data available to train the model")
        return

    if len(np.unique(y)) < 2:
        print(f"Need at least 2 people. Found {len(np.unique(y))}.")
        return

    print("Splitting data into train/validation sets (stratified)...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Creating training pairs (exhaustive + diverse negatives)...")
    try:
        pair_train, label_train = create_pairs(X_train, y_train, negatives_per_positive=3)
        print("Creating validation pairs...")
        pair_val, label_val = create_pairs(X_val, y_val, negatives_per_positive=3)
    except ValueError as e:
        print(f"Error creating pairs: {e}")
        return

    print(f"Train: {len(label_train)} pairs | Val: {len(label_val)} pairs")

    print("Building model...")
    input_shape  = (128, 128, 1)
    base_network = build_base_network(input_shape)
    base_network.summary()

    # Siamese network head
    input_a  = Input(shape=input_shape)
    input_b  = Input(shape=input_shape)
    feat_a   = base_network(input_a)
    feat_b   = base_network(input_b)
    distance = Lambda(euclidean_distance)([feat_a, feat_b])
    model    = Model(inputs=[input_a, input_b], outputs=distance)

    print("Compiling model...")
    model.compile(loss=contrastive_loss, optimizer=Adam(learning_rate=0.0005))

    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=8,
        restore_best_weights=True, verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    )

    print("Training model...")
    model.fit(
        [pair_train[0], pair_train[1]],
        label_train,
        validation_data=([pair_val[0], pair_val[1]], label_val),
        batch_size=32,
        epochs=50,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "siamese_model.keras")
    model.save(model_path)
    print(f"Siamese model saved to {model_path}")

    with open(os.path.join(MODEL_DIR, "model_summary.txt"), "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))

    print("Saving averaged embeddings (1 per person)...")
    save_embeddings(base_network, X, y, label_map)
    print("Training complete!")

if __name__ == "__main__":
    train_model()