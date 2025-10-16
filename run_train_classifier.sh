export CUDA_VISIBLE_DEVICES=2
for lr in 5e-5 1e-5
do
python -m utils.train_classifier \
    --dataset=gyafc_clean \
    --model_name_or_path=models/pretrained_lms/roberta-large \
    --model_save_dir=models/trained_classifier \
    --batch_size=64 \
    --lr=$lr \
    --epoch=10 \
    --eval_step=250 \
    --eval_batch_size=64
    # --debug=64
done