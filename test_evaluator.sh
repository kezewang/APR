export CUDA_VISIBLE_DEVICES='7'
DATASET=yelp
SRC_STYLE=positive
TGT_STYLE=negative
MODEL=gpt2-large
NUM_EXAMPLES=0
K_SAMPLES=1
MAPPING_NAME=train_v3_p_2_n_20
TGT_LABEL=0
echo "*** Start evaluate.py"
python evaluate.py \
    --ppl_model=models/pretrained_lms/gpt2_large \
    --classifier=models/evaluate_classifier/${DATASET}_clean \
    --classifier_tokenizer=models/pretrained_lms/roberta-large \
    --metric=sacrebleu \
    --src_style=${SRC_STYLE} \
    --tgt_style=${TGT_STYLE} \
    --ref_dataset=${DATASET}_clean \
    --output_path=outputs/${DATASET}_clean/${MODEL}/${NUM_EXAMPLES}_shot_${K_SAMPLES}_samples/${MAPPING_NAME}/sum-scale-function-500-shot/${SRC_STYLE}_text-label-pairs_ignore-fluency \
    --results_save_path=results/${DATASET}_clean/${MODEL}/${NUM_EXAMPLES}_shot_${K_SAMPLES}_samples/${MAPPING_NAME}/${SRC_STYLE}_test_evaluator.csv \
    --target_label=${TGT_LABEL} \
    # --case_sensitive