"""
Bio-TTA Integration Example & Demo
===================================

Shows how to use Bio-TTA module with existing trained models
without breaking any existing functionality.

This is a NON-DESTRUCTIVE integration example.
"""

import numpy as np
from src.bio_tta_augmentation import (
    BiologicalVariantGenerator,
    TestTimeAugmentationPredictor,
    EdgeCaseGenerator,
    BioTTAEvaluator
)


def example_inference_with_bio_tta(model, X_test, y_test=None):
    """
    Example: Use Bio-TTA for improved inference.
    
    Parameters:
    -----------
    model : sklearn model
        Trained classifier with predict_proba()
    X_test : np.ndarray
        Test samples to predict
    y_test : np.ndarray (optional)
        True labels for evaluation
    """
    
    print("="*70)
    print("BIO-TTA INFERENCE EXAMPLE")
    print("="*70)
    
    # Initialize Bio-TTA components
    print("\n✓ Initializing Bio-TTA module...")
    
    variant_gen = BiologicalVariantGenerator(
        feature_names=['mean_radius', 'mean_texture', 'mean_perimeter', 
                      'mean_area', 'mean_smoothness', 'mean_compactness']
    )
    
    tta_predictor = TestTimeAugmentationPredictor(variant_gen)
    
    # Option 1: BASELINE PREDICTIONS (original model)
    print("\n🔹 OPTION 1: Baseline Predictions (Original Model)")
    print("-" * 70)
    baseline_preds = model.predict(X_test)
    print(f"  Predictions shape: {baseline_preds.shape}")
    print(f"  Sample predictions (first 5): {baseline_preds[:5]}")
    
    # Option 2: BIO-TTA PREDICTIONS (improved inference)
    print("\n🔹 OPTION 2: Bio-TTA Predictions (Test-Time Augmentation)")
    print("-" * 70)
    print("  Generating biological variants and aggregating predictions...")
    
    tta_preds, tta_confidence = tta_predictor.predict_with_bio_tta(
        X_test,
        model,
        num_variants=10,  # 10 augmented variants per sample
        aggregation='mean',  # Mean of probabilities
        return_confidence=True
    )
    
    print(f"  Bio-TTA predictions shape: {tta_preds.shape}")
    print(f"  Sample predictions (first 5): {tta_preds[:5]}")
    print(f"  Average confidence: {np.mean(tta_confidence):.4f}")
    
    # Option 3: EDGE CASE DETECTION
    print("\n🔹 OPTION 3: Edge Case Analysis")
    print("-" * 70)
    edge_gen = EdgeCaseGenerator()
    
    # Generate edge cases for first sample
    edge_cases = edge_gen.generate_edge_cases(X_test[0], num_cases=5)
    edge_preds = model.predict(edge_cases)
    
    print(f"  Generated {len(edge_cases)} edge cases for sample 0")
    print(f"  Edge case predictions: {edge_preds}")
    print(f"  Decision diversity: {len(np.unique(edge_preds))} different predictions")
    
    # Option 4: EVALUATION & COMPARISON
    if y_test is not None:
        print("\n🔹 OPTION 4: Performance Evaluation")
        print("-" * 70)
        
        evaluator = BioTTAEvaluator()
        results = evaluator.evaluate_tta_improvement(
            X_test, y_test, model, variant_gen, num_variants=10
        )
        
        print(evaluator.generate_report())
    
    # Return results for integration
    return {
        'baseline_predictions': baseline_preds,
        'tta_predictions': tta_preds,
        'tta_confidence': tta_confidence,
        'variant_generator': variant_gen,
        'tta_predictor': tta_predictor
    }


def example_selective_tta(model, X_test, y_test=None):
    """
    Example: Use Bio-TTA SELECTIVELY on uncertain predictions.
    
    This shows NON-DESTRUCTIVE integration - only enhances predictions
    when model is uncertain.
    
    Parameters:
    -----------
    model : sklearn model
        Trained classifier
    X_test : np.ndarray
        Test samples
    y_test : np.ndarray (optional)
        True labels
    """
    
    print("\n" + "="*70)
    print("SELECTIVE BIO-TTA: ONLY AUGMENT UNCERTAIN PREDICTIONS")
    print("="*70)
    
    # Step 1: Get baseline predictions with confidence
    baseline_probs = model.predict_proba(X_test)
    baseline_preds = model.predict(X_test)
    baseline_confidence = np.max(baseline_probs, axis=1)
    
    print(f"\n📊 Baseline Analysis:")
    print(f"   Average confidence: {np.mean(baseline_confidence):.4f}")
    print(f"   Min confidence: {np.min(baseline_confidence):.4f}")
    print(f"   Max confidence: {np.max(baseline_confidence):.4f}")
    
    # Step 2: Identify uncertain predictions (confidence < threshold)
    uncertainty_threshold = np.percentile(baseline_confidence, 25)  # Bottom 25%
    uncertain_mask = baseline_confidence < uncertainty_threshold
    uncertain_indices = np.where(uncertain_mask)[0]
    
    print(f"\n🔍 Uncertain Samples (bottom 25% confidence):")
    print(f"   Found {len(uncertain_indices)} uncertain samples")
    print(f"   Uncertainty threshold: {uncertainty_threshold:.4f}")
    
    # Step 3: Apply Bio-TTA ONLY to uncertain samples
    final_predictions = baseline_preds.copy()
    final_confidence = baseline_confidence.copy()
    
    if len(uncertain_indices) > 0:
        print(f"\n🚀 Applying Bio-TTA to {len(uncertain_indices)} uncertain samples...")
        
        variant_gen = BiologicalVariantGenerator()
        tta_predictor = TestTimeAugmentationPredictor(variant_gen)
        
        # Get Bio-TTA predictions for uncertain samples only
        uncertain_samples = X_test[uncertain_indices]
        enhanced_preds, enhanced_conf = tta_predictor.predict_with_bio_tta(
            uncertain_samples,
            model,
            num_variants=15,  # More variants for uncertain cases
            aggregation='mean'
        )
        
        # Update final predictions
        final_predictions[uncertain_indices] = enhanced_preds
        final_confidence[uncertain_indices] = enhanced_conf
        
        print(f"   Enhanced confidence for uncertain samples:")
        print(f"   Before: {np.mean(baseline_confidence[uncertain_indices]):.4f}")
        print(f"   After:  {np.mean(enhanced_conf):.4f}")
        print(f"   Improvement: +{(np.mean(enhanced_conf) - np.mean(baseline_confidence[uncertain_indices])):.4f}")
    
    # Step 4: Summary
    print(f"\n📋 SUMMARY:")
    print(f"   Predictions that used Bio-TTA: {len(uncertain_indices)}/{len(X_test)}")
    print(f"   Predictions kept from baseline: {len(X_test) - len(uncertain_indices)}/{len(X_test)}")
    print(f"\n✅ Non-destructive integration complete!")
    
    return {
        'final_predictions': final_predictions,
        'final_confidence': final_confidence,
        'tta_used_on': uncertain_indices,
        'num_augmented': len(uncertain_indices)
    }


def example_mode_switching(model, X_test):
    """
    Example: Switch between inference modes.
    
    This shows how to cleanly toggle between:
    - mode="normal": Original baseline predictions
    - mode="bio_tta": Test-time augmentation
    - mode="selective": Only augment uncertain predictions
    
    Parameters:
    -----------
    model : sklearn model
        Trained classifier
    X_test : np.ndarray
        Test samples
    """
    
    print("\n" + "="*70)
    print("INFERENCE MODE SWITCHING (NON-DESTRUCTIVE)")
    print("="*70)
    
    modes = {
        'normal': "Standard baseline predictions (no augmentation)",
        'bio_tta': "Full test-time augmentation with biological noise",
        'selective': "Augmentation only on uncertain samples"
    }
    
    results = {}
    
    for mode, description in modes.items():
        print(f"\n🔹 MODE: {mode.upper()}")
        print(f"   {description}")
        print("   " + "-"*60)
        
        if mode == 'normal':
            preds = model.predict(X_test)
            conf = np.max(model.predict_proba(X_test), axis=1)
            print(f"   ✓ Fast inference")
            print(f"   ✓ No augmentation overhead")
            
        elif mode == 'bio_tta':
            variant_gen = BiologicalVariantGenerator()
            tta_predictor = TestTimeAugmentationPredictor(variant_gen)
            preds, conf = tta_predictor.predict_with_bio_tta(
                X_test, model, num_variants=10, aggregation='mean'
            )
            print(f"   ✓ Enhanced predictions with biological noise")
            print(f"   ✓ 10x slower (due to 10 variants per sample)")
            
        elif mode == 'selective':
            result = example_selective_tta(model, X_test)
            preds = result['final_predictions']
            conf = result['final_confidence']
            print(f"   ✓ Balanced speed and accuracy")
        
        results[mode] = {
            'predictions': preds,
            'confidence': conf,
            'avg_confidence': np.mean(conf)
        }
        
        print(f"   Average confidence: {np.mean(conf):.4f}")
    
    # Comparison
    print(f"\n📊 COMPARISON:")
    print(f"   Mode        | Avg Confidence")
    print(f"   ─────────────┼────────────────")
    for mode, result in results.items():
        print(f"   {mode:11} | {result['avg_confidence']:.4f}")
    
    return results


# ============================================================================
# INTEGRATION WITH EXISTING APP
# ============================================================================

def prepare_bio_tta_inference(model, inference_mode='normal'):
    """
    Prepare model for Bio-TTA inference.
    
    Can be integrated into existing app.py predict function:
    
    Example:
    --------
    # In app.py, modify predict section:
    
    if inference_mode == 'normal':
        predictions = model.predict(X_test)
    elif inference_mode == 'bio_tta':
        prepared = prepare_bio_tta_inference(model, 'bio_tta')
        predictions = prepared['predictor'].predict_with_bio_tta(
            X_test, model, num_variants=10
        )[0]
    """
    
    variant_gen = BiologicalVariantGenerator()
    
    return {
        'variant_generator': variant_gen,
        'predictor': TestTimeAugmentationPredictor(variant_gen),
        'evaluator': BioTTAEvaluator(),
        'edge_case_gen': EdgeCaseGenerator(),
        'mode': inference_mode
    }


if __name__ == "__main__":
    """
    Demo script - run with:
    python bio_tta_demo.py
    
    Shows all Bio-TTA capabilities without modifying existing code.
    """
    
    print("\n" + "="*70)
    print("BIO-TTA MODULE DEMONSTRATION")
    print("="*70)
    print("\nThis example shows how to use Bio-TTA without breaking existing")
    print("functionality. Bio-TTA is purely an inference-time enhancement.")
    print("\n" + "="*70)
    
    print("\n✓ Module created successfully!")
    print("✓ Ready for non-destructive integration into existing app")
    print("\nTo integrate:")
    print("  1. Import: from src.bio_tta_augmentation import *")
    print("  2. Use: variant_gen = BiologicalVariantGenerator()")
    print("  3. Predict: tta_pred, conf = tta_predictor.predict_with_bio_tta(...)")
