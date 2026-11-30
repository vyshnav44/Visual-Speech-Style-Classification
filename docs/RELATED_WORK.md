# Related work versus implemented baseline

The closest published audio-based task reference is Shahar Elisha, Andrew McDowell, Mariano Beguerisse-Díaz and Emmanouil Benetos (2024), *Classification of Spontaneous and Scripted Speech for Multilingual Audio*, IEEE SLT, pp.489–495, DOI10.1109/SLT61566.2024.10832309. [Author manuscript](https://arxiv.org/abs/2412.11896).

That study compares acoustic/prosodic features and audio representations including YAMNet and Whisper on multilingual podcast data with external-domain evaluation. It is related by classification target. Its modality, datasets, labels, splits and aggregation differ from our visual-only CCv2 protocol, so published scores are not placed in our controlled results table or treated as directly comparable.

Our implemented visual GRU is a separate, local baseline: 19 input channels, hidden32,5,121 parameters, followed by recording-level probability averaging over selected windows. It is neither the published audio system nor a replication of its numerical results. No audio-model superiority claim is made.
