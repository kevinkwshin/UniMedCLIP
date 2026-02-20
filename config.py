import os
import yaml
import numpy as np
import torch


class Config:
    _defaults = {
        # Data
        'data_mode': '1d',
        'excel_file': '',
        'data_root': '',
        'text_column': 'text',
        'signal_path_column': 'path',
        'emr_column': None,
        'use_emr_fusion': False,
        'fusion_type': 'gated',
        'input_size': [5000],
        'input_channels': 12,
        'norm_mode': 'zscore',
        'hu_min': 0,
        'hu_max': 120,
        'hu_window': None,       # None, [min,max], or [[min,max],[min,max],...]

        # Signal encoder
        'encoder_type': 'vit',
        'monai_patch_size': 25,
        'monai_embed_dim': 768,
        'monai_num_heads': 12,
        'monai_num_layers': 12,
        'monai_mlp_dim': 3072,
        'use_rope': False,

        # Hiera encoder
        'hiera_embed_dim': 96,
        'hiera_depths': [2, 2, 6, 2],
        'hiera_num_heads': [3, 6, 12, 24],
        'hiera_window_size': 8,
        'hiera_multi_layer': True,
        'hiera_decoder_dim': 256,
        'hiera_decoder_depth': 4,
        'hiera_decoder_heads': 8,

        # Text encoder
        'text_encoder_type': 'medcpt',
        'text_encoder_configs': {
            'biomedbert': {'model_name': 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'pubmedbert': {'model_name': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'medcpt': {'model_name': 'ncbi/MedCPT-Article-Encoder', 'embed_dim': 768, 'max_length': 512, 'pooling': 'cls'},
            'bge-m3': {'model_name': 'BAAI/bge-m3', 'embed_dim': 1024, 'max_length': 8192, 'pooling': 'cls'},
        },
        'embed_dim': 512,
        'clip_model_name': 'ViT-B-16',
        'clip_pretrained': 'laion2b_s34b_b88k',

        # Training
        'seed': 42,
        'epochs': 50,
        'batch_size': 128,
        'warmup_epochs': 2,
        'grad_clip': 1.0,
        'weight_decay': 0.01,
        'use_amp': True,
        'num_workers': 4,

        # Learning rates
        'lr_projection': 1e-4,
        'lr_text_encoder': 1e-4,
        'lr_signal_encoder': 1e-4,

        # Freeze
        'freeze_text_encoder': True,
        'freeze_signal_encoder': False,
        'use_pretrained_signal_encoder': True,
        'freeze_text_projection_after': 10,

        # Gradual unfreezing (text encoder)
        'gradual_unfreeze': False,
        'unfreeze_start_epoch': 10,
        'unfreeze_end_epoch': 30,

        # SWA
        'use_swa': False,
        'swa_start_ratio': 0.75,
        'swa_lr': 5e-5,

        # Loss
        'loss_type': 'clip',
        'siglip_bias': -10.0,

        # Augmentation
        'use_augmentation': True,
        'aug_noise_prob': 0.3,
        'aug_noise_std': 0.05,
        'aug_contrast_prob': 0.0,
        'aug_smooth_prob': 0.0,
        'use_text_augmentation': True,
        'text_aug_prob': 0.3,
        'text_aug_aeda_prob': 0.34,
        'text_aug_aeda_ratio': 0.1,
        'text_aug_sent_drop_prob': 0.3,
        'text_aug_shuffle_prob': 0.33,

        # Logging
        'log_every_n_steps': 1000,
        'eval_every_n_epochs': 2,
        'compute_retrieval_every_n_epochs': 2,
        'save_tsne_every_n_epochs': 1,
        'tsne_num_samples': 500,
        'tsne_perplexity': 30,
        'class_column': None,
        'log_similarity_stats': True,
        'log_feature_variance': True,
        'log_gradient_norms': True,
        'save_metrics_csv': True,
        'eda_image_samples': 5,
        'log_file': 'training_log.txt',
        'metrics_csv': 'training_metrics.csv',

        # MAE
        'mae_epochs': 100,
        'mae_batch_size': 8,
        'mae_lr': 1e-4,
        'mae_warmup_epochs': 5,
        'mae_val_interval': 5,
        'mae_mask_ratio': 0.5,
        'mae_recon_weight': 1.0,
        'mae_contrastive_weight': 0.1,
        'mae_freq_weight': 0.1,
        'mae_cosine_weight': 0.1,
        'mae_use_loss_norm': False,
        'mae_loss_norm_momentum': 0.99,
        'mae_viz_mask_ratio': None,
        'mae_curriculum_masking': False,
        'mae_mask_ratio_start': 0.5,
        'mae_mask_ratio_end': 0.75,

        # Curriculum
        'curriculum_temperature': False,
        'curriculum_temp_start': 0.2,
        'curriculum_temp_end': 0.07,
        'curriculum_text_aug': False,
        'curriculum_aug_start': 0.0,
        'curriculum_aug_end': 0.5,
        'curriculum_easy_to_hard': False,
        'curriculum_sample_start': 0.3,
        'curriculum_sample_end': 1.0,

        # Auto batch size
        'auto_batch_size': False,

        # Debug / Resume
        'debug_mode': False,
        'debug_data_fraction': 0.1,
        'resume_checkpoint': None,
    }

    def __init__(self):
        for key, value in self._defaults.items():
            setattr(self, key, value)
        self.output_dir = './logs/default'

    def load_from_yaml(self, yaml_path):
        with open(yaml_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f) or {}
        for key, value in yaml_config.items():
            setattr(self, key, value)
        config_name = os.path.splitext(os.path.basename(yaml_path))[0]
        self.output_dir = os.path.join('logs', config_name)

    def to_dict(self):
        """Serialize all config attributes to a dict (for passing through mp.spawn)."""
        d = {}
        for key in self._defaults:
            d[key] = getattr(self, key)
        d['output_dir'] = self.output_dir
        if hasattr(self, 'debug_mode'):
            d['debug_mode'] = self.debug_mode
        return d

    def load_from_dict(self, d):
        """Load config from a dict (used by DDP workers to avoid re-reading YAML)."""
        for key, value in d.items():
            setattr(self, key, value)

    @property
    def hu_windows(self):
        """Returns list of [min, max] windows. Handles backward compatibility.
        - hu_window: [0, 120]             -> [[0, 120]]       (1 window)
        - hu_window: [[0,80],[-20,180]]   -> [[0,80],[-20,180]]  (N windows)
        - hu_window: null + hu_min/hu_max -> [[hu_min, hu_max]]   (backward compat)
        """
        hw = self.hu_window
        if hw is not None:
            if isinstance(hw[0], (list, tuple)):
                return [list(w) for w in hw]  # already list of windows
            else:
                return [list(hw)]  # single window [min, max]
        # backward compat: use hu_min / hu_max
        return [[self.hu_min, self.hu_max]]

    @property
    def num_hu_windows(self):
        """Number of HU windowing channels (only meaningful for 3d/2d with hu norm)."""
        hw = self.hu_window
        if hw is not None and isinstance(hw[0], (list, tuple)):
            return len(hw)
        return 1

    @property
    def model_input_channels(self):
        """Actual channel count fed to the model = input_channels × num_hu_windows."""
        return self.input_channels * self.num_hu_windows

    @property
    def text_encoder_output_dim(self):
        return self.embed_dim

    @property
    def openclip_model_name(self):
        return self.clip_model_name

    @property
    def target_depth(self):
        return self.input_size[0] if len(self.input_size) == 3 else 1

    @property
    def target_height(self):
        return self.input_size[1] if len(self.input_size) == 3 else self.input_size[0]

    @property
    def target_width(self):
        return self.input_size[2] if len(self.input_size) == 3 else self.input_size[-1]

    @property
    def image_size(self):
        return self.input_size[1] if len(self.input_size) == 3 else self.input_size[0]

    @property
    def signal_length(self):
        return self.input_size[0] if len(self.input_size) == 1 else self.input_size[-1]

    def get_patch_size(self, spatial_dims):
        ps = self.monai_patch_size
        if isinstance(ps, (list, tuple)):
            if len(ps) == spatial_dims:
                return tuple(ps)
            elif len(ps) == 1:
                return tuple(ps * spatial_dims)
            else:
                raise ValueError(f"patch_size {ps} doesn't match spatial_dims={spatial_dims}")
        return tuple([ps] * spatial_dims)


cfg = Config()


class CurriculumScheduler:
    def __init__(self, start, end, epochs):
        self.start = start
        self.end = end
        self.epochs = max(1, epochs - 1)

    def get(self, epoch):
        p = min(1.0, epoch / self.epochs)
        return self.start + (self.end - self.start) * p


class CurriculumSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, text_column, seed=42):
        self.n = len(dataset)
        self.seed = seed
        self.epoch = 0
        self.ratio = 1.0
        lengths = [len(str(dataset.data.iloc[i][text_column])) for i in range(self.n)]
        self.sorted_idx = np.argsort(lengths)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_ratio(self, r):
        self.ratio = max(0.1, min(1.0, r))

    def __iter__(self):
        n_use = int(self.n * self.ratio)
        idx = self.sorted_idx[:n_use].copy()
        np.random.RandomState(self.seed + self.epoch).shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return int(self.n * self.ratio)
