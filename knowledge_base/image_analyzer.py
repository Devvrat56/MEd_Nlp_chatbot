"""
Image Analyzer Module (Gemini Vision Version)
===========================================
Analyzes medical images using Google's Gemini Vision API for 
state-of-the-art medical diagram and chart interpretation.

Strategy:
1. Vision: Content is sent directly to Gemini 1.5 Flash.
2. Understanding: Gemini "sees" the diagram and interprets labels, 
   spatial relationships, and medical significance natively.
"""

import os
import json
import time
from datetime import datetime
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv

# Load API keys from .env
load_dotenv()

# Medical Diagram Interpretation Prompt
MEDICAL_VISION_PROMPT = """You are a medical image analysis expert. Analyze this image from a professional medical document (Category: {category}, Source: {source}).

Please interpret the diagram's content and meaning.
Return your analysis in this exact JSON format:
{{
    "description": "What this diagram/image shows (1-2 sentences)",
    "image_type": "diagram, chart, microscopy, illustration, table, or scan",
    "medical_relevance": "Why this is important in the context of cancer care",
    "key_details": ["detail 1", "detail 2", "detail 3"],
    "visible_text": "Summary of the most important text labels found in the image"
}}

Return ONLY the JSON. Be medically precise."""


class ImageAnalyzer:
    """Analyzes medical images using Gemini Vision API."""

    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gemini-1.5-flash",
        requests_per_minute: int = 15,
        cache_file: str = 'knowledge_base/image_analysis_cache.json'
    ):
        # Configure Gemini
        resolved_key = api_key or os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
        if not resolved_key:
            print("  ⚠️  WARNING: No Gemini API key found in GOOGLE_API_KEY or GEMINI_API_KEY environment variables.")
        
        genai.configure(api_key=resolved_key)
        self.model = genai.GenerativeModel(model_name)
        
        self.delay_between_requests = 60.0 / requests_per_minute
        self.cache_file = cache_file

        # Load cache
        self.cache = self._load_cache()
        self.results = []
        self.errors = []

    def _load_cache(self) -> dict:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f).get('analyzed', {})
            except: pass
        return {}

    def _save_cache(self):
        cache_data = {
            'analyzed': self.cache,
            'last_updated': datetime.now().isoformat(),
            'total_analyzed': len(self.cache)
        }
        os.makedirs(os.path.dirname(self.cache_file) or '.', exist_ok=True)
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)

    def analyze_single_image(self, image_path: str, category: str = 'unknown', source: str = 'unknown') -> dict:
        """Analyze a single image using Gemini Vision."""
        cache_key = os.path.basename(image_path)
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            # Load the image
            img = Image.open(image_path)

            # Intelligence Step
            prompt = MEDICAL_VISION_PROMPT.format(
                category=category,
                source=source
            )

            response = self.model.generate_content(
                [prompt, img],
                generation_config=genai.types.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )

            # Parse the JSON response
            try:
                result = json.loads(response.text)
            except json.JSONDecodeError:
                # If JSON parsing fails, try to extract JSON from text
                text = response.text
                start = text.find('{')
                end = text.rfind('}') + 1
                if start >= 0 and end > 0:
                    result = json.loads(text[start:end])
                else:
                    raise ValueError(f"Could not parse Gemini response as JSON: {text[:200]}...")
            
            # Cache and return
            self.cache[cache_key] = result
            return result

        except Exception as e:
            return {
                'description': f'Analysis failed: {str(e)[:100]}',
                'image_type': 'error',
                'medical_relevance': 'unknown',
                'key_details': [],
                'visible_text': 'none',
                'error': str(e)
            }

    def analyze_batch(self, image_registry: list, progress_callback=None) -> list:
        total = len(image_registry)
        analyzed = []
        api_count = 0

        print(f"\n  🔬 Starting Gemini Vision Analysis: {total} images")
        print(f"  🧠 Intelligence: Gemini 1.5 Flash")

        for i, img_meta in enumerate(image_registry):
            img_path = img_meta['image_path']
            cache_key = os.path.basename(img_path)
            is_cached = cache_key in self.cache

            analysis = self.analyze_single_image(
                img_path, 
                category=img_meta.get('category', 'unknown'),
                source=img_meta.get('source_pdf', 'unknown')
            )

            enriched = {**img_meta, 'analysis': analysis}
            analyzed.append(enriched)

            if not is_cached:
                api_count += 1
                if i < total - 1: time.sleep(self.delay_between_requests)
                if api_count % 10 == 0: self._save_cache()

            if progress_callback:
                status = "cached" if is_cached else "analyzed"
                progress_callback(i + 1, total, f"{cache_key} ({status})")

            if 'error' in analysis:
                self.errors.append((img_path, analysis['error']))

        self._save_cache()
        self.results = analyzed
        return analyzed

    def save_results(self, output_path: str = 'knowledge_base/image_descriptions.json'):
        medical_images = [r for r in self.results if r.get('analysis', {}).get('image_type') != 'non-medical']
        output = {
            'metadata': {
                'total_analyzed': len(self.results),
                'medical_images': len(medical_images),
                'errors': len(self.errors),
                'analyzed_at': datetime.now().isoformat()
            },
            'images': medical_images
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        return output_path

    def get_image_chunks(self) -> list:
        chunks = []
        for img_data in self.results:
            analysis = img_data.get('analysis', {})
            if analysis.get('image_type') in ('non-medical', 'error'): continue

            description = analysis.get('description', 'Medical image')
            text = f"[IMAGE - {analysis.get('image_type', 'image').upper()}]: {description}\n"
            text += f"Key Details: {', '.join(analysis.get('key_details', []))}\n"
            text += f"Important Labels found: {analysis.get('visible_text', 'none')}"

            chunks.append({
                'text': text,
                'source_file': img_data.get('source_pdf', 'unknown'),
                'category': img_data.get('category', 'cancer_books'),
                'page_range': [img_data.get('page_number', 0), img_data.get('page_number', 0)],
                'section_title': f"Image: {description[:50]}",
                'content_type': 'image',
                'image_path': img_data.get('image_path', ''),
                'word_count': len(text.split()),
                'char_count': len(text)
            })
        return chunks
