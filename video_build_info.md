## 场景
<img src="https://cdn.nlark.com/yuque/0/2026/png/38676224/1775563645322-51634182-1600-4ca9-90f5-271ce7e101da.png" width="1362.2222583087885" title="" crop="0,0,1,1" id="u39a2d010" class="ne-image">

场景1、场景3：至民、晓杰

场景2：徐

场景4：恒睿

## 数据集
该表包含5列，左右滑动

| **场景** | **数据集** | **路径** | **数量** | **备注** |
| :--- | --- | --- | --- | --- |
| 场景1<br/>audio-driven<br/> | HDTF | a6000: /data3/xuwb/HDTF/raw_clip/ | 数据集总共364，全部使用 | 1.  已切分为10s片段，切分前完整视频路径为：/data3/xuwb/HDTF/raw/<br/>2. 视频描述与mp4文件在相同目录下<br/>3. 基本都是高清上半身 |
| | FFIW | a6000:<br/>/data3/xuwb/FFIW/source/ | 1. 数据集总共为8250<br/>2. 已采样737，采样路径：/data3/xuwb/HumanForge/data_path/FFIW_sample_737.txt | 1. 有些样本包含多人、或者非正脸，可能需要进一步样本筛选<br/>2. 也可以考虑只作为音频提取源<br/>3. 未进行时序切分，因为原始的视频一般都不超过10s<br/>4. 视频描述与mp4文件在相同目录下 |
| | FF++ | a6000:<br/>/data3/xuwb/FF++/raw_clip_736/ | 1. 数据集总共977<br/>2. 已采样736，路径/data3/xuwb/HumanForge/data_path/FFpp_sample_736.txt<br/> | 1. **<font style="color:#DF2A3F;">无audio，只有video</font>**<br/>2. 已切分为10s的片段，切分前完整视频路径：/data3/xuwb/FF++/raw/downloaded_videos/<br/>3. 可以考虑使用FFIW的音频，使用FF++的视频帧<br/>4. 视频描述与mp4文件在相同目录下<br/>5. 基本都是上半身 |
| 场景二<br/>HO/HH Interaction | DFD | a6000:<br/>/data3/xuwb/DFD/original_clip/ | 数据集总共363，全部使用 | 1. 相应修改video caption, 生成伪造的虚假视频<br/>2. 已切分为10s片段，切分前完整视频路径：/data3/xuwb/DFD/original_sequences/c23/videos/ |
| | FFIW | - | - | - |
| 场景三<br/>action-driven<br/> | AIST | a6000:<br/>/data3/xuwb/AIST/raw_clip/<br/> | 数据总量1000，全部使用 | 1. 已切分为10s，切分前完整视频路径：/data3/xuwb/AIST/<br/>2. 视频描述在mp4文件相同目录下<br/>3. 舞蹈视频 |
| | TikTok | a6000:<br/>/data3/xuwb/TikTok/raw/video/ | 数据总量340，全部使用 | 1. 暂未进行详细的切分、视频描述<br/>2. 下一节给出可用的前处理参考脚本<br/>3. 舞蹈视频 |
| 场景四<br/>text&image 2 video | 先做：HDTF、FFIW、FF++、DFD<br/>后做：AIST、TikTok等动作幅度较大的舞蹈视频 |  |  | |






## 生成模型
<img src="https://cdn.nlark.com/yuque/0/2026/png/38676224/1775614506774-014d6a9a-e9b5-4bbd-b9ee-326ddf757568.png" width="1885.555605505721" title="" crop="0,0,1,1" id="u7d62ff70" class="ne-image">

+ 以上仅供参考，可以使用更新、效果更好的模型。
+ 每个模型有适用的场景，**<font style="color:#DF2A3F;">每个场景使用不少于2个模型</font>**
+ 下面给出更多常见的视频生成/编辑模型，打对勾的是更推荐的模型
    - [x] kling<font style="background-color:#000000;"></font>
    - [ ] grok
    - [x] veo
    - [x] seedance，豆包上支持seedance的视频生成模型
    - [ ] sora
    - [x] wan [https://tongyi.aliyun.com/wan/explore](https://tongyi.aliyun.com/wan/explore) 通义万相
    - [x] pixverse [https://app.pixverse.ai/home](https://app.pixverse.ai/home) 北京爱诗科技
    - [x] infinitystar [https://github.com/FoundationVision/InfinityStar](about:blank) 字节
    - [x] hallo   [https://github.com/fudan-generative-vision/hallo](https://github.com/fudan-generative-vision/hallo)  复旦&百度
    - [x] StableAnimator  [https://francis-rings.github.io/StableAnimator/](https://francis-rings.github.io/StableAnimator/) 复旦&虎牙&微软亚洲研究院
    - [x] mimicmotion  [https://tencent.github.io/MimicMotion/](https://tencent.github.io/MimicMotion/) 腾讯&上海交大
    - [ ] controlnext   [https://github.com/JIA-Lab-research/ControlNeXt](https://github.com/JIA-Lab-research/ControlNeXt) 香港中文大学
    - [x] hailuoai  [https://hailuoai.com/](https://hailuoai.com/)  MiniMax
    - [ ] hellomeme [https://songkey.github.io/hellomeme/](https://songkey.github.io/hellomeme/)  陌陌
    - [x] CogVideoX  [https://github.com/zai-org/CogVideo](https://github.com/zai-org/CogVideo)  清华&智谱
    - [ ] Scifi  [https://github.com/GVCLab/Sci-Fi](https://github.com/GVCLab/Sci-Fi)  北大&湾大
    - [ ] vidu  [https://www.vidu.cn/](https://www.vidu.cn/)  清华&生树
    - [ ] FCVG  [https://fcvg-inbetween.github.io/](https://fcvg-inbetween.github.io/) 哈工大
    - [x] VACE  [https://ali-vilab.github.io/VACE-Page/](https://ali-vilab.github.io/VACE-Page/) 阿里通义实验室
    - [x] LTX-Video  [https://github.com/Lightricks/LTX-Video](https://github.com/Lightricks/LTX-Video) Lightricks(以色列的公司
    - [x] SkyReels-V2  [https://github.com/SkyworkAI/SkyReels-V2](https://github.com/SkyworkAI/SkyReels-V2)  昆仑万维
    - [ ] self-Forcing  [https://github.com/guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing)  Adobe
    - [ ] MAGI-1  [https://github.com/SandAI-org/MAGI-1](https://github.com/SandAI-org/MAGI-1) sand AI
    - [ ] Hunyuan video

## 数据生成过程中要统一的规范
1. <font style="color:#DF2A3F;">优先生成1280*720p的视频</font>，原始视频的分辨率大小不一，有些需要进行缩放。
2. 每个场景选择的原始样本数，不少于1000个
3. 保留提示词细节(<font style="color:#DF2A3F;">json文件</font>)
4. AIGC视频的命名规范，例如原始视频为HDTF/videoName.mp4，使用的生成模型为Wan、mimicmotion
    1. Wan生成的视频，保存路径最后几级目录为HDTF/Wan/videoName.mp4
    2. mimicmotion生成的视频，保存路径最后几级目录为HDTF/mimicmotion/videoName.mp4
5. 如果生成过程中参考了另一个视频的姿态（场景三）、音频（场景一），要记录映射关系(<font style="color:#DF2A3F;">json文件</font>)。
6. json文件，每一个生成模型生成的数据集，使用一个json文件记录细节。如果某些字段不存在，保留key，对应的value为空字符串。Wan模型的json文件格式如下
7. json文件命名，与对应的视频名保持一致、并放到同一目录下。例如Wan生成视频为HDTF/Wan/videoName.mp4，则对应的json文件为HDTF/Wan/videoName.json

```json
{
  "video_id": "syn_wan21_00123",  
  "scenario_category": "global_synthesis",  // 场景1：audio_driven; 场景2：interaction；场景三：motion_driven; 场景四：global_synthesis

  "file_routing": {
    "generated_raw_video": "/dataset/synthetic/HDTF/Wan/videoName.mp4", //生成的视频路径
    "original_anchor_video": "/dataset/real/HDTF/videoName.mp4"   //原始的视频路径
  },

  "generation_provenance": {
    "model_info": {
      "model_name": "Wan2.1-I2V-14B",
      "model_architecture": "DiT",
      "model_version": "v2.1"
    },
    
    "prompts": {
      "positive_prompt": "realistic home video style, casual and relaxed atmosphere. medium close-up... (完整的拼接Prompt)",
      "negative_prompt": "mutated hands, fused fingers, distorted face, static image, texture boiling"
    },

    "driving_conditions":[ //以下是condition的示例
      {
        "condition_type": "reference_image",
        "condition_source_video": "/dataset/real/kinetics/kinetics_drink_005.mp4",
        "extracted_file_path": "/dataset/conditions/images/kinetics_drink_005_frame0.jpg",
        "description": "Used as the visual anchor for I2V generation."
      },
      {
        "condition_type": "pose_skeleton",
        "condition_source_video": "/dataset/real/aist/aist_dance_099.mp4",
        "extracted_file_path": "/dataset/conditions/poses/aist_dance_099_dwpose.mp4",
        "description": "Used for driving the motion of the reference image."
      },
      {
        "condition_type": "audio_speech",
        "condition_source_video": "/dataset/real/hdtf/hdtf_speech_012.mp4",
        "extracted_file_path": "/dataset/conditions/audio/hdtf_speech_012.wav",
        "description": "Used for lip-sync and audio-driven facial dynamics."
      },
      {
        "condition_type": "spatial_mask",
        "condition_source_video": "/dataset/real/ffiw/ffiw_scene_008.mp4",
        "extracted_file_path": "/dataset/conditions/masks/ffiw_scene_008_object_mask.mp4",
        "description": "Used for local in-painting of the object."
      }
    ],

    "hyperparameters": {
      "resolution": "1280x720",
      "fps": 24,
      "num_frames": 120,
      "seed": 420881,
      "cfg_scale": 5.0,
      "inference_steps": 50,
      "scheduler": "UniPCMultistep" //噪声调度器，采样器算法
    }
  }
}
```



## 其他做相关数据集的论文介绍
| paper | 视频源 & 模型 | 生成方法 | 视频量 | 关注点 |
| --- | --- | --- | --- | --- |
| SynthForensics  2026arxiv<br/><br/>意大利团队 | FF++、DFD<br/>模型：<br/>Wan2.1、CogVideoX、skyReels-V2、Self-Forcing、MAGI-1 | 1.VLM视频理解，生成格式化文本提示词。提示词的细节不清晰<br/>2.进行视频生成 | 1363原始视频<br/>5个生成模型<br/>6815个伪造视频 | Human-centric，以Deepfake为基础。<br/>输出：原始视频、格式化视频、c23、c40<br/>Limt:<br/>1.数据集来源只有FF++，DFD<br/>2.只使用了text2video,image2video没有，比如数字人 |
| HumanSAM 2025ICCV<br/>国防科大 Zhiping Cai | K400<br/>模型：<br/>见右表 | 无生成细节描述 | 810个原始视频<br/>9个生成模型<br/>约6480个伪造视频<br/><img src="https://cdn.nlark.com/yuque/0/2026/png/38676224/1772524436302-bcf0976a-a1b5-45fa-bf7f-3e7de5a80906.png" width="866" title="" crop="0,0,1,1" id="u551b69fb" class="ne-image"> | 有公开数据集，抽查样本效果一般<br/><br/>Limt:<br/>1.数据集中包含一定量的无human样本 |
| ActivityForensics 2026CVPR<br/><br/>罗岸伟 | <br/><br/>模型：<br/>见右表 | 1. video captioning、temporal grounding<br/>2. rewrite descriptions<br/>3. generation and editing<br/>4. replace segment | <img src="https://cdn.nlark.com/yuque/0/2026/png/38676224/1772524398761-d9557960-7398-4332-aa65-96ccbb27ae48.png" width="431" title="" crop="0,0,1,1" id="u13121af3" class="ne-image"> | 时序部分伪造<br/>将生成方法划分为text-driven、pose-driven、region-constrain editing<br/>Limt:<br/>1.使用text-driven，没有说话人脸等场景 |
| AvatarShield 2025arxiv<br/>北大张健 | TikTok、HDTF<br/><br/>型：<br/>见右表<br/> | 1. audio-driven, 提取音频作为合成条件<br/>2. text-driven，用VLM生成caption作为合成条件<br/>3. pose-driven, 提取动作姿势作为合成条件 | <img src="https://cdn.nlark.com/yuque/0/2026/png/38676224/1772527328765-c8a59302-6506-4ef1-bba1-174827b8325a.png" width="601" title="" crop="0,0,1,1" id="ubf98b357" class="ne-image"> | 关注舞蹈视频、说话人。<br/>使用的较多的篇幅，设计MLLM的检测方法<br/><br/>1.关注舞蹈视频和说话人视频 |
| 一些总结 |  | |  | 1. 无交互样本，如human-human, human-object, human-scene<br/>2. 缺少支持LLM的细粒度标注<br/>3. 有限的场景 |

