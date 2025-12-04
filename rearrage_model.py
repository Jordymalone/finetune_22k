import torch
import argparse
import json
from torchsummary import summary
from models import SynthesizerTrn

# adding new speaker embedding, and copy the old embedding to the new one

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./logs/mix_5_300_zh/G_600000.pth", help="origin pretrained model")
    parser.add_argument("--config_dir", type=str, default="./configs/mix_5.json", help="origin config file")
    args = parser.parse_args()

    # model_sd = torch.load(args.model_dir, map_location='cpu')
    # # model_sd_b = torch.load(f'./logs/G_300.pth', map_location='cpu')
    # # origin = model_sd['model']['emb_g.weight'].shape[0]
    # with open(args.config_dir, 'r', encoding='utf-8') as f:
    #     hps = json.load(f)
    
    model_sd = torch.load("./G48k.pth", map_location='cpu')

    # print(model_sd['model'])
    for name, param in model_sd['model'].items():
        print(name, param.shape)
    # max_change_layer = None
    # max_change = 0.0

    # for name_before, param_before in model_sd.items():
    #     print(name_before)
    #     # if name_before in model_sd_b:
    #     #     param_after = model_sd_b[name_before]

    #     #     # 计算参数变化的L2范数
    #     #     change = torch.norm(param_after - param_before)
    #     #     print(f'change: {change.item()}')

    #     #     # 更新最大变化
    #     #     if change > max_change:
    #     #         max_change = change
    #     #         max_change_layer = name_before

    # print("Max change layer:", max_change_layer)
    # print("Max change:", max_change.item())

    # # valid_speakers amount
    # valid_speakers = list(hps['speakers'].keys())
    # before = hps['data']['n_speakers']
    # if hps['data']['n_speakers'] > len(valid_speakers):
    #     # adding new speaker embedding, and copy the old embedding to the new one
    #     old_emb_g = model_sd['model']['emb_g.weight']
    #     new_emb_g = torch.zeros((len(valid_speakers), old_emb_g.shape[1]))
    #     new_emb_g = torch.concat((old_emb_g, new_emb_g), dim=0)

    #     for i, speaker in enumerate(valid_speakers):
    #         update_index = i + hps['data']['n_speakers']
    #         new_emb_g[update_index, :] = old_emb_g[hps['speakers'][speaker], :]
    #         hps['speakers'][speaker] = update_index
    #     hps['data']['n_speakers'] = len(valid_speakers) + hps['data']['n_speakers']

    #     model_sd['model']['emb_g.weight'] = new_emb_g
    #     with open("./finetune_result/finetune_speaker.json", 'w', encoding='utf-8') as f:
    #         json.dump(hps, f, indent=2)
    #     torch.save(model_sd, "./finetune_result/G_latest.pth")
    
    #     print(f'befor: {before}, after: {model_sd["model"]["emb_g.weight"].shape[0]}')