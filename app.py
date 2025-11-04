from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import re

# ========== APP SETUP ==========
app = Flask(__name__)
MODEL_PATH = 'CoffeeLeafModel.h5'  # model file name
model = load_model(MODEL_PATH)

# Define classes (same order as training)
CLASS_NAMES = ['Coffee_Diseased', 'Coffee_Healthy', 'Coffee_Rust']

# ========== ROUTES ==========

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/translations', methods=['GET'])
def get_translations():
    """Parse tran.txt and return translations as JSON"""
    translations = {
        'en': {},
        'or': {},
        'am': {}
    }
    
    try:
        with open('tran.txt', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        current_section = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Detect section headers
            if 'English to Afaan Oromoo' in line:
                current_section = 'or'
                continue
            elif 'English to Amharic' in line:
                current_section = 'am'
                continue
            
            # Parse translation lines (format: "1.English text = Translated text")
            # Handle both formats: "10.Result: Coffee_Diseased = ..." and "10. Result: Coffee_Diseased = ..."
            match = re.match(r'\d+\.\s*(.+?)\s*=\s*(.+)', line)
            if match and current_section:
                english_text = match.group(1).strip()
                translated_text = match.group(2).strip()
                
                # Map English text to keys
                if 'Coffee Leaf Disease Detection' in english_text:
                    translations['en']['title'] = 'Coffee Leaf Disease Detection'
                    translations[current_section]['title'] = translated_text
                elif 'Image Disease Detection' in english_text:
                    translations['en']['subtitle'] = 'Image Disease Detection'
                    translations[current_section]['subtitle'] = translated_text
                elif 'Choose photo' in english_text or 'Choose file' in english_text:
                    translations['en']['choose_file'] = 'Choose photo'
                    translations[current_section]['choose_file'] = translated_text
                elif 'Detect Disease' in english_text:
                    translations['en']['detect_btn'] = 'Detect Disease'
                    translations[current_section]['detect_btn'] = translated_text
                elif 'Clear' in english_text and not 'clear,' in english_text.lower():
                    translations['en']['clear_btn'] = 'Clear'
                    translations[current_section]['clear_btn'] = translated_text
                elif 'Confidence:' in english_text:
                    translations['en']['confidence'] = 'Confidence:'
                    translations[current_section]['confidence'] = translated_text
                elif 'Result: Coffee_Diseased' in english_text or 'Detected: Coffee_Diseased' in english_text:
                    # Handle line 10/26 which has multiple detected types
                    # Support both "Result:" and "Detected:" for backward compatibility
                    translations['en']['detected_diseased'] = 'Result: Coffee_Diseased'
                    translations['en']['detected_healthy'] = 'Result: Coffee_Healthy'
                    translations['en']['detected_rust'] = 'Result: Coffee_Rust'
                    
                    # Parse the translated text which may contain multiple parts separated by commas
                    # For Oromoo: "Bu'aa: Buna_Dhukkuba,  Result: Coffee_Healthy  = Bu'aa: Buna_Fayyaa, Result: Coffee_Rust = Bu'aa: Buna_Dafaa"
                    # For Amharic: "ውጤት፡ ቡና_የታመመ ,  Result: Coffee_Healthy = ውጤት፡ ቡና_ጤናማ , Result: Coffee_Rust = ውጤት፡ ቡና_ዝገት"
                    
                    # Parse format: "trans1, Result: Coffee_Healthy = trans2, Result: Coffee_Rust = trans3"
                    # OR: "Result: Coffee_Diseased = trans1, Result: Coffee_Healthy = trans2, Result: Coffee_Rust = trans3"
                    # The translated_text contains all three parts
                    
                    # Extract Coffee_Diseased translation (first part before any "Result:" or "Detected:")
                    if 'Result: Coffee_Healthy' in translated_text or 'Detected: Coffee_Healthy' in translated_text:
                        # First part is everything before "Result: Coffee_Healthy" or "Detected: Coffee_Healthy"
                        if 'Result: Coffee_Healthy' in translated_text:
                            first_part = translated_text.split('Result: Coffee_Healthy')[0]
                        else:
                            first_part = translated_text.split('Detected: Coffee_Healthy')[0]
                        # Remove trailing commas and spaces (handle ", " and ",")
                        first_part = first_part.rstrip().rstrip(',').strip()
                        if first_part:
                            translations[current_section]['detected_diseased'] = first_part
                    else:
                        # If no Coffee_Healthy found, the whole thing might be just the first part
                        if translated_text:
                            translations[current_section]['detected_diseased'] = translated_text.strip()
                    
                    # Extract Coffee_Healthy translation
                    if 'Result: Coffee_Healthy' in translated_text or 'Detected: Coffee_Healthy' in translated_text:
                        # Find the part after "Result: Coffee_Healthy =" or "Detected: Coffee_Healthy ="
                        if 'Result: Coffee_Healthy =' in translated_text:
                            part = translated_text.split('Result: Coffee_Healthy =')[1]
                        elif 'Detected: Coffee_Healthy =' in translated_text:
                            part = translated_text.split('Detected: Coffee_Healthy =')[1]
                        else:
                            # Try without the = sign
                            if 'Result: Coffee_Healthy' in translated_text:
                                part = translated_text.split('Result: Coffee_Healthy')[1]
                            else:
                                part = translated_text.split('Detected: Coffee_Healthy')[1]
                        # Extract up to the next "Result:" or end of string
                        if 'Result: Coffee_Rust' in part:
                            part = part.split('Result: Coffee_Rust')[0]
                        elif 'Detected: Coffee_Rust' in part:
                            part = part.split('Detected: Coffee_Rust')[0]
                        # Remove trailing commas and spaces (handle ", " and ",")
                        part = part.rstrip().rstrip(',').strip()
                        if part:
                            translations[current_section]['detected_healthy'] = part
                    
                    # Extract Coffee_Rust translation
                    if 'Result: Coffee_Rust' in translated_text or 'Detected: Coffee_Rust' in translated_text:
                        # Find the part after "Result: Coffee_Rust =" or "Detected: Coffee_Rust ="
                        if 'Result: Coffee_Rust =' in translated_text:
                            part = translated_text.split('Result: Coffee_Rust =')[1]
                        elif 'Detected: Coffee_Rust =' in translated_text:
                            part = translated_text.split('Detected: Coffee_Rust =')[1]
                        else:
                            # Try without the = sign
                            if 'Result: Coffee_Rust' in translated_text:
                                part = translated_text.split('Result: Coffee_Rust')[1]
                            else:
                                part = translated_text.split('Detected: Coffee_Rust')[1]
                        # This is the last part, remove trailing commas and spaces (handle ", " and ",")
                        part = part.rstrip().rstrip(',').strip()
                        if part:
                            translations[current_section]['detected_rust'] = part
                
                # Handle "Detected Label:" - derive from detected patterns
                if 'detected_diseased' in translations[current_section]:
                    # Extract the prefix (before the disease name)
                    detected_text = translations[current_section]['detected_diseased']
                    if ':' in detected_text:
                        prefix = detected_text.split(':')[0] + ':'
                        translations[current_section]['detected_label'] = prefix
                    elif '፡' in detected_text:  # Amharic colon
                        prefix = detected_text.split('፡')[0] + '፡'
                        translations[current_section]['detected_label'] = prefix
                
                if 'detected_label' not in translations['en']:
                    translations['en']['detected_label'] = 'Result:'
        
        # Apply conversion instructions (lines 30-31)
        # Convert "Faayilii Filadhu" to "Suuraa Filadhu" for Afaan Oromoo
        if 'choose_file' in translations['or']:
            translations['or']['choose_file'] = translations['or']['choose_file'].replace('Faayilii Filadhu', 'Suuraa Filadhu')
            translations['or']['choose_file'] = translations['or']['choose_file'].replace('Faayilii filadhu', 'Suuraa filadhu')
            translations['or']['choose_file'] = translations['or']['choose_file'].replace('Faayilii filadha', 'Suuraa filadhu')
        
        # Convert "ፋይል ይምረጡ" to "ፎቶ ይምረጡ" for Amharic
        if 'choose_file' in translations['am']:
            translations['am']['choose_file'] = translations['am']['choose_file'].replace('ፋይል ይምረጡ', 'ፎቶ ይምረጡ')
        
        # Apply conversion instructions (lines 34-36)
        # Convert "Detected Label" to "Result" for English
        if 'detected_label' in translations['en']:
            translations['en']['detected_label'] = translations['en']['detected_label'].replace('Detected Label:', 'Result:')
            translations['en']['detected_label'] = translations['en']['detected_label'].replace('Detected Label', 'Result')
        
        # Convert "Argama" to "Bu'aa" for Afaan Oromoo
        for key in ['detected_label', 'detected_diseased', 'detected_healthy', 'detected_rust']:
            if key in translations['or']:
                translations['or'][key] = translations['or'][key].replace('Argama:', "Bu'aa:")
                translations['or'][key] = translations['or'][key].replace('Argama', "Bu'aa")
        
        # Convert "ተገኝቷል" to "ውጤት" for Amharic
        for key in ['detected_label', 'detected_diseased', 'detected_healthy', 'detected_rust']:
            if key in translations['am']:
                translations['am'][key] = translations['am'][key].replace('ተገኝቷል፡', 'ውጤት፡')
                translations['am'][key] = translations['am'][key].replace('ተገኝቷል', 'ውጤት')
        
        # Final cleanup: Remove any trailing commas and spaces from all translations
        for lang in ['or', 'am']:
            for key in ['detected_diseased', 'detected_healthy', 'detected_rust']:
                if key in translations[lang]:
                    # Remove trailing commas and spaces
                    translations[lang][key] = translations[lang][key].rstrip().rstrip(',').strip()
        
        # Ensure all keys exist
        for key in ['title', 'subtitle', 'choose_file', 'detect_btn', 'clear_btn', 'detected_label', 'confidence', 'detected_diseased', 'detected_healthy', 'detected_rust']:
            if key not in translations['en']:
                # Set defaults
                defaults = {
                    'title': 'Coffee Leaf Disease Detection',
                    'subtitle': 'Image Disease Detection',
                    'choose_file': 'Choose photo',
                    'detect_btn': 'Detect Disease',
                    'clear_btn': 'Clear',
                    'detected_label': 'Result:',
                    'confidence': 'Confidence:',
                    'detected_diseased': 'Result: Coffee_Diseased',
                    'detected_healthy': 'Result: Coffee_Healthy',
                    'detected_rust': 'Result: Coffee_Rust'
                }
                translations['en'][key] = defaults.get(key, '')
        
        return jsonify(translations)
    except Exception as e:
        # Return default translations if file read fails
        return jsonify({
            'en': {
                'title': 'Coffee Leaf Disease Detection',
                'subtitle': 'Image Disease Detection',
                'choose_file': 'Choose photo',
                'detect_btn': 'Detect Disease',
                'clear_btn': 'Clear',
                'detected_label': 'Result:',
                'confidence': 'Confidence:',
                'detected_diseased': 'Result: Coffee_Diseased',
                'detected_healthy': 'Result: Coffee_Healthy',
                'detected_rust': 'Result: Coffee_Rust'
            },
            'or': {},
            'am': {}
        })

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', message="No file uploaded!")
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', message="Please choose an image file!")

    # Save uploaded image temporarily
    file_path = os.path.join('static', file.filename)
    file.save(file_path)

    # Image preprocessing
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = round(100 * np.max(prediction), 2)

    return render_template('index.html',
                           filename=file.filename,
                           predicted_label=predicted_class,
                           confidence=confidence)

# ========== RUN APP ==========
if __name__ == '__main__':
    app.run(debug=True)
