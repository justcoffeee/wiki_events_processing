"""Append/update a source-linked ranking audit without altering earlier report text."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'model/evaluations/lstm_qwen_train_test_20261105_01'
QFT=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
LFT=ROOT/'model/Llama/fine_tune_4epoch/runs/run_20261030_01'
START='<!-- RANKING_METRICS_20261112_START -->'
END='<!-- RANKING_METRICS_20261112_END -->'
NA='Chưa đủ dữ liệu để tính'


def load(path):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def ranking(name):
    value=load(OUT/f'{name}.json')
    if value is not None:value['_source_path']=f'model/evaluations/ranking_metrics_20261112_01/{name}.json'
    return value


def rel(path):
    return str(Path(path).relative_to(ROOT)).replace('\\','/') if path else ''


def add(rows,model,model_id,epoch,split,pair_n=None,acc=None,f1=None,loss=None,rank=None,pred=None,log=None,ckpt=None,note='',f1_kind='macro',parse_invalid=None,uncertain=None):
    eligible=rank['expected_persons']-rank['excluded_no_pair_persons'] if rank else None
    if rank and rank['invalid_or_uncertain_pairs']==0:
        if parse_invalid is None:parse_invalid=0
        if uncertain is None:uncertain=0
    rows.append(dict(model=model,model_id=model_id,epoch=epoch,split=split,pairwise_pairs=pair_n,
                     accuracy=acc, f1=f1, f1_kind=f1_kind, loss=loss,
                     tau_b=rank['kendall_tau_b_mean'] if rank else None,
                     spearman_rho=rank['spearman_rho_mean'] if rank else None,
                     exact_match=rank['exact_match'] if rank else None,
                     exact_match_count=rank['exact_match_count'] if rank else None,
                     rank_persons=rank['evaluated_persons'] if rank else None,
                     eligible_persons=eligible,rank_pairs=rank['evaluated_ranking_pairs'] if rank else None,
                     expected_rank_pairs=rank['expected_pairs'] if rank else None,
                     excluded_persons_incomplete=rank['excluded_incomplete_persons'] if rank else None,
                     excluded_persons_no_pair=rank['excluded_no_pair_persons'] if rank else None,
                     excluded_rank_pairs=rank['excluded_ranking_pairs'] if rank else None,
                     invalid_or_uncertain_pairs=rank['invalid_or_uncertain_pairs'] if rank else None,
                     parse_invalid_pairs=parse_invalid,uncertain_pairs=uncertain,
                     missing_pairs=rank['missing_pairs'] if rank else None,
                     predictions=rel(pred),log=rel(log),checkpoint=rel(ckpt),
                     ranking_metrics=rank.get('_source_path','') if rank else '',note=note))


def make_rows():
    rows=[]
    pho=ROOT/'model/phobert'
    trainer=load(pho/'order_model/checkpoint-25000/trainer_state.json')
    evals=[v for v in trainer['log_history'] if 'eval_accuracy' in v]
    for epoch, m in enumerate(evals,1):
        ck=pho/'order_model'/f'checkpoint-{6250*epoch}'
        add(rows,'PhoBERT fine-tune','vinai/phobert-base',epoch,'validation · 20.000 cặp',
            pair_n=20000,acc=m['eval_accuracy'],f1=m['eval_f1'],loss=m['eval_loss'],
            pred=None,log=ck/'trainer_state.json',ckpt=ck,
            note='F1 lớp dương từ Trainer; không có dự đoán cặp kèm person/source-row để tính ranking trên chính 20.000 cặp.',f1_kind='positive')
        r=ranking(f'phobert_epoch_{epoch}_report100')
        add(rows,'PhoBERT fine-tune','vinai/phobert-base',epoch,'validation · mẫu ranking 100 nhân vật',
            rank=r,pred=pho/f'result_epoch_{epoch}.csv',log=pho/'order_events.py',ckpt=ck,
            note='Mẫu 100 nhân vật khác bộ 20.000 cặp; _order() so sánh mọi cặp có hướng, nhưng không lưu từng đầu ra cặp.')
    lrun=ROOT/'model/LSTM/runs/all_data_4epochs_01'
    for ep in range(1,5):
        m=load(lrun/f'epoch_{ep:02d}_metrics.json');r=ranking(f'lstm_all_epoch_{ep}_train')
        add(rows,'LSTM BiLSTM toàn dữ liệu','PairBiLSTM 3.955.906 tham số',ep,'train toàn bộ · không holdout',
            pair_n=m['n_training_pairs'],acc=m['train_accuracy'],f1=m['train_macro_f1'],loss=m['train_loss'],rank=r,
            pred=OUT/'lstm_all'/f'epoch_{ep}_predictions.csv',log=lrun/'training.log',ckpt=lrun/f'checkpoint_epoch_{ep:02d}.pt',
            note='Accuracy/F1/Loss trên 2 hướng/cặp; ranking trên 796.766 cặp vô hướng cùng nguồn với Qwen/Llama all-data.')
    lhold=BASE/'lstm'
    for ep in range(1,5):
        for split in ('train','validation','test'):
            saved_original=ep==4 and split in ('train','test')
            m=load(lhold/f'{split}_metrics.json') if saved_original else load(OUT/'lstm_holdout'/f'epoch_{ep}_{split}_metrics.json')
            r=ranking(f'lstm_holdout_epoch_{ep}_{split}')
            add(rows,'LSTM BiLSTM holdout','PairBiLSTM 96/64/64',ep,split,
                pair_n=m['n_pairs'] if m else None,acc=m['pairwise_accuracy'] if m else None,
                f1=m['macro_f1'] if m else None,loss=m['loss'] if m else None,rank=r,
                pred=(lhold/f'{split}_predictions.csv' if saved_original else OUT/'lstm_holdout'/f'epoch_{ep}_{split}_predictions.csv') if m else None,
                log=lhold/'training.log',ckpt=lhold/f'checkpoint_epoch_{ep:02d}.pt',
                note='Split theo nhân vật, seed 42; checkpoint chọn bằng validation loss epoch 4.')
    full={
        'Qwen zero-shot':('Qwen/Qwen2.5-0.5B-Instruct',ROOT/'model/qwen/zero_shot/runs/all_data_20261022_01','qwen_zero_all'),
        'Qwen few-shot 3 ví dụ':('Qwen/Qwen2.5-0.5B-Instruct',ROOT/'model/qwen/few_shot/runs/all_data_3shot_20261023_01','qwen_few_all'),
        'Qwen CoT zero-shot':('Qwen/Qwen2.5-0.5B-Instruct',ROOT/'model/qwen/CoT/runs/all_data_20261023_01','qwen_cot_all'),
        'Llama zero-shot':('TinyLlama/TinyLlama-1.1B-Chat-v1.0',ROOT/'model/Llama/zero_shot/runs/all_data_20261026_01','llama_zero_all'),
        'Llama few-shot':('TinyLlama/TinyLlama-1.1B-Chat-v1.0',ROOT/'model/Llama/few_shot/runs/all_data_20261028_01','llama_few_all'),
        'Llama CoT zero-shot':('TinyLlama/TinyLlama-1.1B-Chat-v1.0',ROOT/'model/Llama/CoT_zero_shot/runs/all_data_20261029_04','llama_cot_all'),
    }
    for model,(mid,run,key) in full.items():
        m=load(run/'metrics.json');r=ranking(key)
        add(rows,model,mid,'—','toàn dữ liệu · không holdout',
            pair_n=m['n_expected_pairs'],acc=m['pairwise_accuracy_all'],f1=m['macro_f1_all'],rank=r,
            pred=run/'predictions.csv',log=run/'progress.jsonl',ckpt=(run/'model' if (run/'model').exists() else None),
            note='Cùng nguồn 796.766 cặp; invalid/UNCERTAIN loại nguyên nhân vật khỏi ranking. Accuracy/F1 gốc tính invalid là sai.',
            parse_invalid=m.get('invalid',0),uncertain=m.get('uncertain',0))
    for variant,label in (('zero_shot','Qwen zero-shot · split lại'),('few_shot','Qwen few-shot · split lại'),('cot','Qwen CoT · split lại')):
        for split in ('train','validation','test'):
            m=load(BASE/variant/f'{split}_metrics.json');r=ranking(f'qwen_{variant}_{split}')
            add(rows,label,'Qwen/Qwen2.5-0.5B-Instruct','—',split,
                pair_n=m['n_pairs'],acc=m['pairwise_accuracy'],f1=m['macro_f1'],rank=r,
                pred=BASE/variant/f'{split}_predictions.csv',log=BASE/variant/'partition_log.json',
                note='Tách dự đoán all-data theo split Qwen fine-tune; 9.587 cặp nguồn không qua làm sạch nghiêm hơn.',
                parse_invalid=m.get('parse_invalid',0),uncertain=m.get('uncertain',0))
    qhistory=load(QFT/'history.json')
    for ep,h in enumerate(qhistory,1):
        for split in ('train','validation','test'):
            if ep==1:
                if split=='train':
                    p=BASE/'qwen_fine_tune/train_predictions.csv';m=load(BASE/'qwen_fine_tune/train_metrics.json')
                else:
                    p=QFT/'evaluation'/split/'predictions.csv';m=load(QFT/'evaluation'/split/'metrics.json')
            else:
                p=OUT/f'qwen_ft_epoch_{ep}_{split}'/'predictions.csv'
                m=load(OUT/f'qwen_ft_epoch_{ep}_{split}'/'metrics.json')
            r=ranking(f'qwen_ft_epoch_{ep}_{split}')
            add(rows,'Qwen fine-tune LoRA','Qwen/Qwen2.5-0.5B-Instruct',ep,split,
                pair_n=m.get('n_pairs',m.get('expected_pairs')) if m else h['train_samples'] if split=='train' else h['validation_samples'] if split=='validation' else 116074,
                acc=m['pairwise_accuracy'] if m else None,f1=m['macro_f1'] if m else None,
                loss=h['train_completion_loss'] if split=='train' else h['validation_completion_loss'] if split=='validation' else None,
                rank=r,pred=p if m else None,log=QFT/'history.json',ckpt=QFT/'checkpoints'/f'epoch_{ep}'/'adapter',
                note='Loss là completion loss của quá trình fit, không tính từ nhãn. Chưa có suy luận checkpoint này.' if not m else 'Split theo nhân vật, seed 42; epoch 1 được chọn bằng validation loss.')
    for ep in range(1,5):
        em=load(LFT/f'epoch_{ep}_metrics.json')
        add(rows,'Llama fine-tune LoRA','TinyLlama/TinyLlama-1.1B-Chat-v1.0',ep,'train · 4.096 cặp mẫu',
            pair_n=4096,loss=em['train_loss'],log=LFT/'steps.jsonl',ckpt=LFT/f'checkpoint-epoch-{ep}',
            note='Chỉ có train loss; thiếu train_predictions_epoch_*.jsonl để tính Accuracy/F1/ranking train.')
        for split in ('validation','test'):
            m=em['validation'] if split=='validation' else load(LFT/f'test_epoch_{ep}_metrics.json')
            r=ranking(f'llama_ft_epoch_{ep}_{split}')
            add(rows,'Llama fine-tune LoRA','TinyLlama/TinyLlama-1.1B-Chat-v1.0',ep,split,
                pair_n=m['n_pairs'],acc=m['pairwise_accuracy'],f1=m['macro_f1'],loss=m['loss'],rank=r,
                pred=LFT/f'{split}_predictions_epoch_{ep}.jsonl',log=LFT/'steps.jsonl',ckpt=LFT/f'checkpoint-epoch-{ep}',
                note='Cặp mẫu theo nhân vật riêng; validation 509 cặp/27 người, test 512 cặp/32 người. Không cùng cohort với Qwen/LSTM.')
    smoke=[
        ('smoke_lstm','LSTM smoke','BiLSTM 32/32, 1 epoch',ROOT/'model/experiments/runs/smoke_bilstm_metrics_final/metrics.json',ROOT/'model/experiments/runs/smoke_bilstm_predict_final/predictions.jsonl',ROOT/'model/experiments/runs/smoke_bilstm_train_v2'),
        ('smoke_phobert','PhoBERT smoke','vinai/phobert-base, reference',ROOT/'model/phobert/runs/layout_metrics_check_20261022/metrics.json',ROOT/'model/phobert/runs/smoke_phobert_reference_v2/predictions.jsonl',ROOT/'model/phobert/order_model'),
        ('smoke_qwen','Qwen smoke zero-shot','Qwen/Qwen2.5-0.5B-Instruct',ROOT/'model/qwen/runs/layout_metrics_check_20261022/metrics.json',ROOT/'model/qwen/runs/qwen05b_zero_shot_smoke_02/predictions.jsonl',None),
    ]
    for key,model,mid,mp,pp,cp in smoke:
        m=load(mp);r=ranking(key)
        add(rows,model,mid,'—','smoke test · 12 nhân vật',pair_n=m['n_pairs'],acc=m['accuracy'],f1=m['macro_f1'],rank=r,
            pred=pp,log=mp,ckpt=cp,note='Chỉ là smoke test 157 cặp; dataset_v1/smoke_dataset, không cùng cohort với các run lớn.',
            parse_invalid=m.get('parse_errors',0),uncertain=m.get('uncertain_or_failed',0)-m.get('parse_errors',0))
    return rows


def number(v):
    return NA if v is None else f'{v:.5f}' if isinstance(v,float) else f'{v:,}'.replace(',','.')


def link(path,label):
    return f'[{label}]({path.replace(" ","%20")})' if path else '—'


def build():
    rows=make_rows()
    qwen_incomplete=any(
        r['accuracy'] is None or r['tau_b'] is None
        for r in rows
        if r['model']=='Qwen fine-tune LoRA'
    )
    csv_path=OUT/'summary.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=[START,'','## Bổ sung Kendall’s Tau-b, Spearman’s Rho và Exact Match (12/11/2026)','',
        'Bảng này là phép kiểm lại **từ dự đoán đã lưu hoặc suy luận chỉ cho checkpoint còn thiếu dự đoán**. Các bảng phía trên được giữ nguyên để bảo toàn lịch sử. Tau-b và Rho được tính theo từng nhân vật rồi lấy trung bình; năm trùng dùng thứ hạng trung bình trong Rho. Exact Match cho phép đổi chỗ sự kiện cùng năm. Ranking dùng số lần thắng cặp của pipeline, hòa theo thứ tự ngẫu nhiên cố định không dựa vào năm; riêng PhoBERT dùng thứ tự đã xuất. Nhân vật có một cặp thiếu, lỗi parse hoặc `UNCERTAIN` bị loại khỏi cả ba metric ranking. Các cặp cùng năm bị loại từ lúc tạo cặp nhưng năm trùng vẫn được giữ trong tương quan thứ hạng.','',
        f'Bảng máy đọc: {link(rel(csv_path),"summary.csv")}. Kiểm tra cùng cặp/split: {link(rel(OUT/"pair_alignment.json"),"pair_alignment.json")} (năm run so với Qwen zero-shot: 796.766 cặp, 0 lệch; ba biến thể Qwen trên ba split: 0 cặp thiếu hoặc sai nhãn gốc). Script: {link(rel(OUT/"compute.py"),"compute.py")}, {link(rel(OUT/"build_report.py"),"build_report.py")}.','',
        '| Model / biến thể | Epoch | Split | Cặp Accuracy/F1 | Accuracy | F1 | Loss | Tau-b | Spearman Rho | Exact Match | Người ranking | Cặp ranking | Loại do thiếu/lỗi (`người`; `parse`; `UNCERTAIN`; `thiếu`) | Nguồn |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|']
    for r in rows:
        count=f"{number(r['exact_match_count'])}/{number(r['rank_persons'])} ({number(r['exact_match'])})" if r['rank_persons'] else NA
        persons=f"{number(r['rank_persons'])}/{number(r['eligible_persons'])}" if r['rank_persons'] is not None else NA
        pairs=f"{number(r['rank_pairs'])}/{number(r['expected_rank_pairs'])}" if r['rank_pairs'] is not None else NA
        excl=f"{number(r['excluded_persons_incomplete'])}; {number(r['parse_invalid_pairs'])}; {number(r['uncertain_pairs'])}; {number(r['missing_pairs'])}" if r['excluded_persons_incomplete'] is not None else NA
        sources=', '.join([link(r['predictions'],'dự đoán'),link(r['ranking_metrics'],'rank JSON'),link(r['log'],'log'),link(r['checkpoint'],'checkpoint')])
        lines.append(f"| {r['model']} | {r['epoch']} | {r['split']} | {number(r['pairwise_pairs'])} | {number(r['accuracy'])} | {number(r['f1'])} | {number(r['loss'])} | {number(r['tau_b'])} | {number(r['spearman_rho'])} | {count} | {persons} | {pairs} | {excl} | {sources} |")
    lines.extend(['',
        '**Phạm vi và giới hạn.** PhoBERT có 20.000 cặp validation để đo Accuracy/F1/Loss và một mẫu **khác** gồm 100 nhân vật cho ranking ở từng epoch. F1 PhoBERT là F1 lớp dương; F1 các dòng khác là macro-F1. Kết quả LSTM cũ và các lượt prompt Qwen/Llama là **toàn dữ liệu, không phải test holdout**. Qwen/LSTM holdout dùng cùng split theo nhân vật của `model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01/data/manifest.json` với seed 42; Qwen prompt được phân tách lại từ dự đoán all-data, còn bộ fine-tune đã loại 9.587 cặp thêm theo quy tắc làm sạch. Llama fine-tune dùng split khác, chỉ lấy 4.096 cặp train, 509 validation và 512 test. Ba dòng smoke dùng 12 người/157 cặp trên smoke_dataset. Không so sánh trực tiếp các cohort này như cùng một test set. LSTM holdout epoch 4 dùng lại file train/test GPU đã lưu; suy luận CPU mới cho các epoch khác có thể lệch vài nhãn sát ngưỡng do số học CPU/GPU.','',
        '**Thiếu dữ liệu.** Dòng ghi “Chưa đủ dữ liệu để tính” ở metric ranking thiếu file dự đoán có thể nối về nhân vật và sự kiện. PhoBERT validation 20.000 cặp thiếu dự đoán gắn person/source-row; Llama fine-tune train thiếu `train_predictions_epoch_1..4.jsonl`. '
        + ('Các dòng Qwen fine-tune chưa hoàn tất suy luận sẽ được cập nhật khi file `qwen_ft_epoch_{epoch}_{split}/predictions.csv` và `metrics.json` xuất hiện. ' if qwen_incomplete else '')
        + 'Loss để trống khi file nguồn chỉ có nhãn hoặc likelihood hai lớp không tương ứng với loss huấn luyện.','',
        '**Run thử chưa hoàn tất.** Llama CoT `all_data_20261029_01` và `pilot_20261029_02` dừng sau 8 cặp lỗi parse; `pilot_constrained_20261029_03` chỉ có 64/796.766 cặp. Qwen `qwen05b_zero_shot_smoke_01` có `failure_status.json`. Các run này **Chưa đủ dữ liệu để tính** metric ranking toàn phạm vi; cần dự đoán hoàn chỉnh cho mọi cặp đủ điều kiện của từng nhân vật. Không suy luận tiếp hoặc sửa checkpoint của chúng.','',
        END,''])
    report=ROOT/'result.md'
    original=report.read_text(encoding='utf-8') if report.exists() else '# Kết quả\n'
    block='\n'.join(lines)
    if START in original:
        before=original.split(START,1)[0]
        after=original.split(END,1)[1] if END in original else ''
        report.write_text(before+block+after,encoding='utf-8')
    else:
        report.write_text(original.rstrip()+"\n\n"+block,encoding='utf-8')
    print(f'Wrote {len(rows)} rows: {csv_path} and {report}')


if __name__=='__main__':build()
