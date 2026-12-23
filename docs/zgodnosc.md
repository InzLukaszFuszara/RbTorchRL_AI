# Klasy TorchRL i ich odpowiedniki

Lista obejmuje wszystkie 628 publicznych nazw TorchRL 0.15.0 z wymienionych niżej modułów. 212 ma w gemie tę samą
nazwę, 130 ma odpowiednik pod inną nazwą, a 286 nie jest przeniesionych. Kreska oznacza brak odpowiednika. Różnice w działaniu
opisuje [README](../README.md#zgodność-z-torchrl), a zgodność listy z kodem sprawdza `test/documentation_test.rb`.

Moduły `torchrl.envs.llm`, `torchrl.modules.llm`, `torchrl.objectives.llm`, `torchrl.data.llm`, `torchrl.render` i
`torchrl.services` są w całości poza planem: wymagają vLLM, Transformers, MuJoCo w Pythonie albo Ray.

## torchrl.collectors

Te same nazwy: `Collector`, `Evaluator`, `MultiAsyncCollector`, `MultiCollector`, `MultiSyncCollector`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `BaseCollector` | `Collectors::Collector` | wspólnej klasy bazowej nie ma |
| `AsyncCollector` | `Collectors::MultiAsyncCollector` | z jednym procesem |
| `MultiProcessedWeightUpdater`, `VanillaWeightUpdater`, `WeightUpdaterBase` | `Collectors::MultiCollector#update_policy_weights` | jeden sposób przekazywania wag |
| `RayWeightUpdater`, `RemoteModuleWeightUpdater` | – | wiele maszyn jest poza planem |
| `AsyncBatchedCollector`, `ProfileConfig`, `bootstrap_estimate`, `paired_comparison` | – | nieprzeniesione |

## torchrl.data

Te same nazwy: `Binary`, `Bounded`, `Categorical`, `Composite`, `LazyMemmapStorage`, `LazyTensorStorage`, `ListStorage`, `MCTSForest`, `MultiCategorical`, `MultiOneHot`, `MultiStep`, `OneHot`, `PrioritizedReplayBuffer`, `PrioritizedSampler`, `PrioritizedSliceSampler`, `RandomSampler`, `ReplayBuffer`, `ReplayBufferEnsemble`, `RoundRobinWriter`, `Sampler`, `SamplerWithoutReplacement`, `SliceSampler`, `Storage`, `TensorSpec`, `Unbounded`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `BoundedContinuous` | `Data::Bounded` | typ podaje opcja dtype |
| `UnboundedContinuous`, `UnboundedDiscrete` | `Data::Unbounded` | typ podaje opcja dtype |
| `TensorDictReplayBuffer` | `Data::ReplayBuffer` | bufor zawsze przechowuje TensorDict |
| `TensorDictPrioritizedReplayBuffer` | `Data::PrioritizedReplayBuffer` | jak wyżej |
| `TensorDictRoundRobinWriter`, `Writer` | `Data::RoundRobinWriter` |  |
| `TensorDictMaxValueWriter` | `Data::MaxValueWriter` |  |
| `TensorStorage` | `Data::LazyTensorStorage` | pamięć powstaje przy pierwszym zapisie |
| `LazyStackStorage` | `Data::ListStorage` | osobny słownik na element |
| `MinariExperienceReplay` | `Data::Datasets.minari` | Minari 0.5, pliki HDF5 czyta Python |
| `D4RLExperienceReplay` | `Data::Datasets.d4rl` | plik HDF5 czyta Python |
| `StorageCheckpointerBase`, `FlatStorageCheckpointer`, `H5StorageCheckpointer`, `ListStorageCheckpointer`, `NestedStorageCheckpointer`, `StorageEnsembleCheckpointer`, `TensorStorageCheckpointer`, `CompressedListStorageCheckpointer` | `Data::ReplayBuffer#save` | jeden format zapisu |
| `SamplerEnsemble`, `StorageEnsemble`, `WriterEnsemble` | `Data::ReplayBufferEnsemble` | łączy całe bufory |
| `OfflineToOnlineReplayBuffer` | `Data::ReplayBufferEnsemble` | dwa bufory z opcją fractions |
| `traj`, `filter_trajectories`, `find_start_stop_traj`, `iter_trajectories` | `Collectors.split_trajectories` | jest tylko podział na trajektorie |
| `HERReplayBuffer`, `HindsightStrategy`, `SubgoalTriplet`, `DensifyReward` | – | cele zastępcze (HER) nieprzeniesione |
| `SliceSamplerWithoutReplacement`, `StreamingSliceSampler`, `ConsumingSampler`, `StalenessAwareSampler`, `PromptGroupSampler` | – | nieprzeniesione; są cztery podstawowe sposoby losowania |
| `AtariDQNExperienceReplay`, `GenDGRLExperienceReplay`, `OpenMLExperienceReplay`, `OpenXExperienceReplay`, `RobosetExperienceReplay`, `VD4RLExperienceReplay`, `LeRobotExperienceReplay` | – | zbiory nieprzeniesione; dane można dopisać przez ReplayBuffer#extend |
| `BaseDatasetExperienceReplay`, `HuggingFaceDatasetAdapter`, `LeRobotDatasetAdapter`, `ReplayDatasetAdapter`, `ReplayDatasetExporter`, `ReplayDatasetImporter`, `lerobot_columns_to_tensordict`, `load_dataset`, `register_dataset`, `ReplayBufferDataset`, `StorageDataset` | – | integracje z pakietami Pythona |
| `RayReplayBuffer`, `RemoteTensorDictReplayBuffer`, `StoreStorage`, `RateLimitedReplayBuffer` | – | wiele maszyn jest poza planem |
| `ActionTokenizerBase`, `UniformActionTokenizer`, `VocabTailActionTokenizer`, `RobotDatasetMetadata`, `VideoClipRef`, `clear_video_decoder_cache`, `set_video_decoder_cache_size`, `validate_vla_tensordict` | – | modele VLA są poza planem |
| `TensorDictMap`, `TensorMap`, `QueryModule`, `HashToInt`, `BinaryToDecimal`, `RandomProjectionHash`, `SipHash`, `Tree` | – | nieprzeniesione; MCTSForest ma własny słownik stanów |
| `Flat2TED`, `Nested2TED`, `TED2Flat`, `TED2Nested`, `H5Combine`, `H5Split`, `CompressedListStorage`, `ImmutableDatasetWriter` | – | nieprzeniesione |
| `Choice`, `NonTensor`, `Stacked`, `StackedComposite`, `check_no_exclusive_keys`, `consolidate_spec`, `contains_lazy_spec` | – | specyfikacje o zmiennym kształcie i bez tensorów nieprzeniesione |
| `ConditionalUpdateResult`, `SampleUnit`, `Sequence`, `Trajectory`, `TrajectoryPredicate`, `Transition`, `prefill_replay_buffer`, `tensordict_collate`, `DEFAULT_DONE_KEYS`, `DEVICE_TYPING` | – | typy i funkcje pomocnicze bez odpowiednika |

## torchrl.envs

Te same nazwy: `ActionChunkTransform`, `ActionDiscretizer`, `ActionMask`, `ActionScaling`, `BinarizeReward`, `BurnInTransform`, `CatFrames`, `CatTensors`, `CenterCrop`, `ClipTransform`, `Compose`, `Crop`, `DoubleToFloat`, `EndOfLifeTransform`, `EnvBase`, `ExcludeTransform`, `FiniteTensorDictCheck`, `FlattenObservation`, `GrayScale`, `GymLikeEnv`, `InitTracker`, `NoopResetEnv`, `ObservationNorm`, `ParallelEnv`, `PendulumEnv`, `PermuteTransform`, `RNDTransform`, `RandomTruncationTransform`, `RenameTransform`, `Resize`, `Reward2GoTransform`, `RewardClipping`, `RewardScaling`, `RewardSum`, `RunningMeanStd`, `SelectTransform`, `SerialEnv`, `SignTransform`, `SqueezeTransform`, `StepCounter`, `TargetReturn`, `TensorDictPrimer`, `TicTacToeEnv`, `ToTensorImage`, `TrajCounter`, `Transform`, `TransformedEnv`, `UnsqueezeTransform`, `VecNorm`, `check_env_specs`, `exploration_type`, `step_mdp`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `GymEnv` | `Envs::GymnasiumEnv` | proces Pythona z Gymnasium |
| `GymWrapper` | `Envs::GymLikeEnv` | obiekt Ruby z metodami reset i step |
| `AntEnv`, `HopperEnv`, `HumanoidEnv`, `Walker2dEnv`, `MujocoEnv` | `Envs::GymnasiumEnv` | przez Gymnasium, np. Hopper-v5 |
| `ModelBasedEnvBase`, `DreamerEnv`, `WorldModelEnv`, `ImaginedEnv` | `Envs::ModelBasedEnv` |  |
| `DTypeCastTransform` | `Envs::DTypeCast` |  |
| `FrameSkipTransform` | `Envs::FrameSkip` |  |
| `DeviceCastTransform` | `Envs::EnvBase#to` | urządzenie zmienia całe środowisko |
| `MultiStepTransform` | `Data::MultiStep` | jako postproc kolektora |
| `VecNormV2` | `Envs::VecNorm` |  |
| `ObservationTransform`, `UnaryTransform` | `Envs::Transform` | podklasa definiuje apply_transform |
| `ExplorationType`, `set_exploration_type` | `Modules.with_exploration_type` | symbole zamiast typu wyliczeniowego |
| `AsyncEnvPool`, `ProcessorAsyncEnvPool`, `ThreadingAsyncEnvPool`, `MultiThreadedEnv`, `MultiThreadedEnvWrapper` | – | jest ParallelEnv i MultiAsyncCollector |
| `EnvCreator`, `EnvMetaData`, `env_creator`, `get_env_metadata` | – | środowisko procesu tworzy blok Ruby |
| `BraxEnv`, `BraxWrapper`, `CraftGroundEnv`, `CraftGroundWrapper`, `DMControlEnv`, `DMControlWrapper`, `GenesisEnv`, `GenesisWrapper`, `HabitatEnv`, `IsaacGymEnv`, `IsaacGymWrapper`, `IsaacLabWrapper`, `JumanjiEnv`, `JumanjiWrapper`, `LBForagingEnv`, `LBForagingWrapper`, `LiberoEnv`, `LiberoWrapper`, `MJLabEnv`, `MJLabWrapper`, `MOGymEnv`, `MOGymWrapper`, `MeltingpotEnv`, `MeltingpotWrapper`, `MujocoPlaygroundAgentMapping`, `MujocoPlaygroundAgentSpec`, `MujocoPlaygroundEnv`, `MujocoPlaygroundWrapper`, `OpenMLEnv`, `OpenSpielEnv`, `OpenSpielWrapper`, `PettingZooEnv`, `PettingZooWrapper`, `ProcgenEnv`, `ProcgenWrapper`, `RoboHiveEnv`, `SMACv2Env`, `SMACv2Wrapper`, `SafetyGymnasiumEnv`, `SafetyGymnasiumWrapper`, `UnityMLAgentsEnv`, `UnityMLAgentsWrapper`, `VmasEnv`, `VmasWrapper` | – | biblioteki Pythona; symulator zarejestrowany w Gymnasium można otworzyć przez GymnasiumEnv |
| `get_available_libraries`, `gym_backend`, `set_gym_backend`, `register_gym_spec_conversion`, `default_info_dict_reader` | – | dotyczą bibliotek Pythona |
| `ChessEnv`, `FinancialRegimeEnv`, `CubeBowlEnv`, `MenagerieEnv`, `MenagerieTask`, `MicroDuckEnv`, `MicroDuckSkillController`, `MicroDuckSkillEnv`, `MicroDuckTask`, `MicroDuckTaskSampler`, `SatelliteEnv`, `SatelliteAttitudeTransform`, `SatelliteMacroAction`, `ToyVLAEnv` | – | gotowe środowiska i zadania nieprzeniesione |
| `MacroAction`, `MacroPrimitive`, `MacroPrimitiveTransform`, `HumanoidMacroAction`, `TargetMacroAction`, `RobotMacroAction`, `RobotMacroActionMode`, `CartesianSolver`, `URScriptPrimitive`, `URScriptPrimitiveTransform` | – | sterowanie robotami nieprzeniesione |
| `R3MTransform`, `VC1Transform`, `VIPTransform`, `VIPRewardTransform`, `DecodeVideoTransform`, `ActionTokenizerTransform` | – | wymagają wag albo bibliotek Pythona |
| `AutoResetEnv`, `AutoResetTransform`, `VecGymEnvTransform` | – | środowiska, które same się resetują, nieprzeniesione |
| `ClosedLoopMultiAction`, `MultiAction`, `ConditionalPolicySwitch`, `ConditionalSkip`, `DiscreteActionProjection`, `FlattenAction`, `LastAction`, `MeanActionSelector` | – | transformacje akcji nieprzeniesione |
| `LineariseRewards`, `SuccessReward`, `NextObservationDelta`, `NextStateReconstructor`, `TerminateTransform`, `DoneTransform` | – | transformacje nagród i końca epizodu nieprzeniesione |
| `BatchSizeTransform`, `ExpandAs`, `Hash`, `ModuleTransform`, `PinMemoryTransform`, `PolicyAgeFilter`, `PolicyVersion`, `RandomCropTensorDict`, `RayTransform`, `RemoveEmptySpecs`, `Stack`, `TimeMaxPool`, `Timer`, `DreamerDecoder`, `gSDENoise` | – | nieprzeniesione |
| `MarlGroupMapType`, `check_marl_grouping`, `make_composite_from_td`, `make_tensordict`, `terminated_or_truncated` | – | funkcje pomocnicze bez odpowiednika |

## torchrl.modules

Te same nazwy: `Actor`, `AdditiveGaussianModule`, `BatchRenorm1d`, `CEMPlanner`, `ConvNet`, `DTActor`, `DecisionTransformer`, `DecisionTransformerInferenceWrapper`, `Delta`, `DiffusionActor`, `DistributionalQValueActor`, `DreamerActor`, `DreamerV3BlockGRU`, `DreamerV3DiscreteActor`, `DreamerV3ImageDecoder`, `DreamerV3ImageEncoder`, `DreamerV3MLP`, `EGreedyModule`, `FlowMatchingModel`, `FlowMatchingPolicy`, `GRUModule`, `IndependentNormal`, `LSTMModule`, `MCTSScore`, `MLP`, `MPPIPlanner`, `MultiAgentConvNet`, `MultiAgentMLP`, `NoisyLinear`, `NormalParamExtractor`, `ObsDecoder`, `ObsEncoder`, `OneHotCategorical`, `OneHotOrdinal`, `OneStepModel`, `OneStepPolicy`, `OnlineDTActor`, `Ordinal`, `PUCTScore`, `PercentileValueNorm`, `PopArtValueNorm`, `ProbabilisticActor`, `QMixer`, `QValueActor`, `RSSMPosterior`, `RSSMPosteriorV3`, `RSSMPrior`, `RSSMPriorV3`, `RSSMRollout`, `RSSMRolloutV3`, `RSSMStateEstimatorV3`, `RandomPolicy`, `RunningValueNorm`, `SimplicialNormalization`, `SymExpTwoHot`, `TanhNormal`, `TdMpc2Planner`, `TdMpc2QEnsemble`, `TruncatedNormal`, `UCB1TunedScore`, `UCBScore`, `VDNMixer`, `ValueNorm`, `ValueOperator`, `WorldModel`, `WorldModelWrapper`, `recurrent_mode`, `symexp`, `symlog`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `SafeModule` | `Modules::TensorDictModule` |  |
| `SafeSequential`, `SafeProbabilisticTensorDictSequential` | `Modules::TensorDictSequential` |  |
| `SafeProbabilisticModule` | `Modules::ProbabilisticActor` |  |
| `QValueModule`, `QValueHook` | `Modules::QValueActor` |  |
| `DistributionalQValueModule`, `DistributionalQValueHook` | `Modules::DistributionalQValueActor` |  |
| `DistributionalDQNnet` | `Modules::MLP` | np. out_features: [51, 4] |
| `DdpgMlpActor`, `DdpgMlpQNet` | `Modules::MLP` | bez gotowych rozmiarów z artykułu |
| `DdpgCnnActor`, `DdpgCnnQNet` | `Modules::ConvNet` | z MLP w Modules::Sequential |
| `DuelingCnnDQNet` | `Modules::DuelingMLP` | z ConvNet w Modules::Sequential |
| `ActorValueOperator`, `ActorCriticOperator`, `ActorCriticWrapper` | `Modules::TensorDictSequential` | wspólny koder aktora i krytyka |
| `EGreedyWrapper` | `Modules::EGreedyModule` | za polityką w TensorDictSequential |
| `AdditiveGaussianWrapper` | `Modules::AdditiveGaussianModule` | jak wyżej |
| `OrnsteinUhlenbeckProcessModule`, `OrnsteinUhlenbeckProcessWrapper` | `Modules::OrnsteinUhlenbeckModule` | jak wyżej |
| `NormalParamWrapper` | `Modules::NormalParamExtractor` |  |
| `MaskedCategorical` | `Modules::Distributions::Categorical` | opcja mask |
| `MaskedOneHotCategorical` | `Modules::Distributions::OneHotCategorical` | opcja mask |
| `LSTM`, `LSTMCell` | `Modules::LSTMModule` |  |
| `GRU`, `GRUCell` | `Modules::GRUModule` |  |
| `set_recurrent_mode` | `Modules.with_recurrent_mode` |  |
| `MPCPlannerBase` | `Modules::MPCPlanner` |  |
| `MultiAgentNetBase` | `Modules::MultiAgentNet` |  |
| `DreamerV3BlockGRUCell` | `Modules::DreamerV3BlockGRU` |  |
| `reset_noise` | `Modules::NoisyLinear#reset_noise` |  |
| `EXP3Score`, `MCTSScores` | – | trzy pozostałe oceny są przeniesione |
| `ValueTransform`, `ComposeValueTransform`, `IdentityValueTransform`, `SignedHyperbolicValueTransform`, `SymLogValueTransform`, `signed_hyperbolic`, `signed_parabolic` | – | są tylko funkcje symlog i symexp |
| `TanhDelta`, `TanhModule`, `ReparamGradientStrategy`, `distributions`, `distributions_maps`, `has_analytic_entropy`, `has_analytic_kl` | – | nieprzeniesione |
| `ConsistentDropout`, `ConsistentDropoutModule`, `Conv3dNet`, `NoisyLazyLinear`, `Squeeze2dLayer`, `SqueezeLayer`, `TransformerModule`, `CausalTransformer` | – | warstwy nieprzeniesione |
| `CrossCriticGroupSpec`, `CrossGroupCritic`, `GPWorldModel`, `RBFController`, `LowLevelController`, `MultiStepActorWrapper`, `DreamerV3SeededPolicy` | – | nieprzeniesione |
| `LeRobotPolicyWrapper`, `TinyVLA`, `VLAWrapperBase`, `LMHeadActorValueOperator`, `LLMMaskedCategorical` | – | modele językowe i VLA są poza planem |
| `RecurrentMatmulPrecision`, `RecurrentMatmulPrecisionUserMode`, `get_recurrent_matmul_precision`, `set_recurrent_matmul_precision`, `canonicalize_rnn_subset`, `positions_from_is_init`, `segment_causal_mask_from_is_init` | – | szczegóły implementacji w PyTorch |
| `VmapModule`, `export_onnx_policy`, `functional`, `get_env_transforms_from_module`, `get_primers_from_module`, `set_exploration_modules_spec_from_env` | – | funkcje pomocnicze bez odpowiednika |

## torchrl.objectives

Te same nazwy: `A2CLoss`, `ACTLoss`, `BCLoss`, `CQLLoss`, `ClipPPOLoss`, `CrossQLoss`, `DDPGLoss`, `DQNLoss`, `DTLoss`, `DiffusionBCLoss`, `DiscreteCQLLoss`, `DiscreteIQLLoss`, `DiscreteSACLoss`, `DistributionalDQNLoss`, `DreamerActorLoss`, `DreamerModelLoss`, `DreamerV3ActorLoss`, `DreamerV3Loss`, `DreamerV3ModelLoss`, `DreamerV3ValueLoss`, `DreamerValueLoss`, `FQLLoss`, `GAE`, `GAILLoss`, `HardUpdate`, `IPPOLoss`, `IQLLoss`, `KLAdaptiveLR`, `KLPENPPOLoss`, `LossModule`, `MAPPOLoss`, `MultiAgentGAE`, `OnlineDTLoss`, `PPOLoss`, `QMixerLoss`, `REDQLoss`, `RNDLoss`, `ReinforceLoss`, `SACLoss`, `SoftUpdate`, `TD0Estimator`, `TD1Estimator`, `TD3BCLoss`, `TD3Loss`, `TDLambdaEstimator`, `TQCLoss`, `TargetNetUpdater`, `TdMpc2Loss`, `VTrace`, `distance_loss`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `ValueEstimatorBase` | `Objectives::ValueEstimator` |  |
| `TD0Estimate` | `Objectives::TD0Estimator` | starsza nazwa |
| `TD1Estimate` | `Objectives::TD1Estimator` | starsza nazwa |
| `TDLambdaEstimate` | `Objectives::TDLambdaEstimator` | starsza nazwa |
| `ValueEstimators`, `default_value_kwargs` | `Objectives::LossModule#make_value_estimator` | symbole, np. :td_lambda |
| `hold_out_net`, `hold_out_params` | `Modules.hold_out` |  |
| `two_hot_encode` | `Modules::TwoHot#encode` |  |
| `two_hot_decode` | `Modules::SymExpTwoHot#decode` |  |
| `two_hot_cross_entropy` | `Modules::TwoHot#loss` |  |
| `group_optimizers` | `Trainers::OptimizerGroup` |  |
| `categorical_kl_balanced`, `categorical_kl_terms` | `Objectives::DreamerV3ModelLoss` | wewnątrz straty |
| `TransitiveQLoss`, `WorldModelLoss`, `ExponentialQuadraticCost` | – | nieprzeniesione |
| `AUTO_LOSS_MASK_KEYS`, `add_random_module`, `next_state_value` | – | szczegóły implementacji |

## torchrl.record

Te same nazwy: `CSVLogger`, `PixelRenderTransform`, `TensorboardLogger`, `VideoRecorder`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `MLFlowLogger`, `WandbLogger` | – | usługi z klientem w Pythonie; własny dziennik potrzebuje metod log_scalar i log_hparams |
| `Every`, `LoggerMonitor`, `ProcessLogger`, `RayLogger`, `TensorDictRecorder` | – | nieprzeniesione |

## torchrl.trainers

Te same nazwy: `DQNTrainer`, `DreamerV3Optimizer`, `EarlyStopping`, `PPOTrainer`, `SACTrainer`, `TdMpc2Trainer`, `Trainer`.

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `A2CTrainer`, `CQLTrainer`, `DDPGTrainer`, `FQLTrainer`, `IQLTrainer`, `ReinforceTrainer`, `TD3Trainer` | `Trainers::Trainer` | bez from_env; stratę i kolektor podaje się samemu |
| `OnPolicyTrainer` | `Trainers::PPOTrainer` |  |
| `OfflineToOnlineTrainer`, `GRPOTrainer` | – | nieprzeniesione |
| `EvaluatorHook`, `LogValidationReward` | `Trainers::Evaluator` |  |
| `TrainerHookBase` | `Trainers::Trainer#attach` |  |
| `ReplayBufferTrainer` | `Trainers::Trainer` | opcja replay_buffer |
| `OptimizerHook` | `Trainers::Trainer` | opcja optimizer |
| `TargetNetUpdaterHook` | `Trainers::Trainer` | opcja target_updater |
| `ValueEstimatorHook` | `Trainers::Trainer` | opcja preprocess |
| `LogScalar` | `Trainers::Trainer#record` |  |
| `CountFramesLog` | `Collectors::Collector#frames` |  |
| `UpdateWeights` | `Collectors::MultiCollector#update_policy_weights` |  |
| `UTDRHook`, `DreamerV3UpdateRatio` | `Trainers::Trainer` | opcja optim_steps, a w from_env utd_ratio i replay_ratio |
| `RewardNormalizer` | `Envs::VecNorm` |  |
| `OptimizationStepper`, `DefaultOptimizationStepper`, `DreamerV3OptimizationStepper`, `TdMpc2OptimizationStepper` | `Trainers::Trainer` | podklasy trenera |
| `BatchSubSampler`, `ClearCudaCache`, `LRSchedulerHook`, `LogTiming`, `MixedPrecisionOptimizationStepper`, `SelectKeys`, `mask_batch` | – | nieprzeniesione; własny blok dodaje Trainer#on |

## torchrl.weight_update

| TorchRL | Ruby | Uwagi |
| --- | --- | --- |
| `WeightSyncScheme`, `MultiProcessWeightSyncScheme`, `SharedMemWeightSyncScheme`, `WeightStrategy` | `Collectors::MultiCollector#update_policy_weights` | wagi trafiają do procesów razem ze zleceniem |
| `NoWeightSyncScheme` | `Collectors::MultiCollector` | opcja update_weights: false |
| `InitialSyncTransport`, `MPTransport`, `SharedMemTransport`, `TransportBackend`, `WeightSyncBackend` | – | szczegóły implementacji |
| `DistributedTransport`, `DistributedWeightSyncScheme`, `RPCTransport`, `RPCWeightSyncScheme`, `RayModuleTransformScheme`, `RayTransport`, `RayWeightSyncScheme` | – | wiele maszyn jest poza planem |
