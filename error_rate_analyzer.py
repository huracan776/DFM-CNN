import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from skimage import measure
import pandas as pd
import matplotlib
matplotlib.use('Agg')

class ErrorRateAnalyzer:

    def analyze_image_threshold(self, image_path, image_name):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read image: {image_path}")
            return None, None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        thresholds = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 127]
        
        print(f"\n=== Analyzing image: {image_name} ===")
        print("Threshold\tContour count\tValid particles")
        print("-" * 30)
        
        best_threshold = 50
        max_valid_particles = 0
        threshold_results = []
        
        for thresh_val in thresholds:
            _, thresh = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            valid_particles = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 50:
                    valid_particles += 1
            
            contour_count = len(contours)
            print(f"{thresh_val}\t{contour_count}\t\t{valid_particles}")
            
            threshold_results.append({
                'threshold': thresh_val,
                'total_contours': contour_count,
                'valid_particles': valid_particles,
                'thresh_image': thresh.copy()
            })
            
            if valid_particles > max_valid_particles:
                max_valid_particles = valid_particles
                best_threshold = thresh_val
        
        print(f"Recommended threshold: {best_threshold} (detected {max_valid_particles} valid particles)")
        
        return best_threshold, max_valid_particles

    def calculate_shape_metrics(self, contour):
        area = cv2.contourArea(contour)
        if area <= 0:
            return None
            
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
        else:
            circularity = 0
        
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if height > 0:
            aspect_ratio = max(width, height) / min(width, height)
        else:
            aspect_ratio = 1
        
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
        else:
            solidity = 0
        
        x, y, w, h = cv2.boundingRect(contour)
        extent = area / (w * h) if w * h > 0 else 0
        
        return {
            'area': area,
            'perimeter': perimeter,
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'solidity': solidity,
            'extent': extent
        }

    def classify_particle(self, metrics, thresholds):
        if not metrics:
            return False
            
        criteria_met = 0
        
        if metrics['circularity'] >= thresholds['circularity_min']:
            criteria_met += 1
        if metrics['aspect_ratio'] <= thresholds['aspect_ratio_max']:
            criteria_met += 1
        if metrics['solidity'] >= thresholds['solidity_min']:
            criteria_met += 1
        if metrics['extent'] >= thresholds['extent_min']:
            criteria_met += 1
            
        return criteria_met >= thresholds['min_criteria']

    def analyze_classification_error(self, image_path, image_name):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read image: {image_path}")
            return None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        best_threshold, _ = self.analyze_image_threshold(image_path, image_name)
        
        _, thresh = cv2.threshold(gray, best_threshold, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        is_high_image = 'high' in image_name.lower()
        thresholds = self.high_thresholds if is_high_image else self.normal_thresholds
        
        print(f"\n=== {image_name} Classification Error Analysis ===")
        print(f"Using {'strict' if is_high_image else 'lenient'} standards for classification")
        print(f"Classification thresholds: circularity≥{thresholds['circularity_min']}, aspect_ratio≤{thresholds['aspect_ratio_max']}, solidity≥{thresholds['solidity_min']}, extent≥{thresholds['extent_min']}")
        print(f"Minimum criteria count: {thresholds['min_criteria']}")
        
        total_particles = 0
        correctly_classified = 0
        incorrectly_classified = 0
        
        classification_details = []
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 50:
                total_particles += 1
                
                metrics = self.calculate_shape_metrics(contour)
                if metrics:
                    is_circular = self.classify_particle(metrics, thresholds)
                    
                    true_label = True
                    
                    if is_circular == true_label:
                        correctly_classified += 1
                    else:
                        incorrectly_classified += 1
                    
                    classification_details.append({
                        'particle_id': i+1,
                        'area': metrics['area'],
                        'circularity': metrics['circularity'],
                        'aspect_ratio': metrics['aspect_ratio'],
                        'solidity': metrics['solidity'],
                        'extent': metrics['extent'],
                        'predicted': is_circular,
                        'true_label': true_label,
                        'correct': is_circular == true_label
                    })
        
        if total_particles > 0:
            error_rate = (incorrectly_classified / total_particles) * 100
        else:
            error_rate = 0
        
        print(f"Total particles: {total_particles}")
        print(f"Correctly classified: {correctly_classified}")
        print(f"Incorrectly classified: {incorrectly_classified}")
        print(f"Error rate: {error_rate:.2f}%")
        
        return {
            'image_name': image_name,
            'total_particles': total_particles,
            'correctly_classified': correctly_classified,
            'incorrectly_classified': incorrectly_classified,
            'error_rate': error_rate,
            'classification_details': classification_details,
            'thresholds_used': thresholds,
            'is_high_image': is_high_image
        }

def main():
    target_images = []
    
    input_dir = None
    
    print("Starting classification error rate analysis...")
    
    analyzer = ErrorRateAnalyzer()
    all_results = []
    
    for img_name in target_images:
        img_path = os.path.join(input_dir, img_name)
        if os.path.exists(img_path):
            result = analyzer.analyze_classification_error(img_path, img_name.replace('.tif', ''))
            if result:
                all_results.append(result)
        else:
            print(f"Image file does not exist: {img_path}")
    
    print("\n" + "="*60)
    print("Classification Error Rate Analysis Summary:")
    print("="*60)
    
    high_images = []
    normal_images = []
    
    for result in all_results:
        print(f"{result['image_name']}: Error rate {result['error_rate']:.2f}% "
              f"(Total particles: {result['total_particles']}, Errors: {result['incorrectly_classified']})")
        
        if result['is_high_image']:
            high_images.append(result)
        else:
            normal_images.append(result)
    
    print(f"\nImages containing 'high' ({len(high_images)} images):")
    for result in high_images:
        print(f"  {result['image_name']}: {result['error_rate']:.2f}%")
    
    print(f"\nNormal images ({len(normal_images)} images):")
    for result in normal_images:
        print(f"  {result['image_name']}: {result['error_rate']:.2f}%")
    
    all_details = []
    for result in all_results:
        for detail in result['classification_details']:
            detail['image_name'] = result['image_name']
            detail['is_high_image'] = result['is_high_image']
            all_details.append(detail)
    
    if all_details:
        df = pd.DataFrame(all_details)
        df.to_csv('classification_error_analysis.csv', index=False)
        print(f"\nDetailed classification results saved to: classification_error_analysis.csv")
    
    summary_data = []
    for result in all_results:
        summary_data.append({
            'image_name': result['image_name'],
            'total_particles': result['total_particles'],
            'correctly_classified': result['correctly_classified'],
            'incorrectly_classified': result['incorrectly_classified'],
            'error_rate': result['error_rate'],
            'is_high_image': result['is_high_image']
        })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('error_rate_summary.csv', index=False)
        print(f"Error rate summary saved to: error_rate_summary.csv")

if __name__ == "__main__":
    main()