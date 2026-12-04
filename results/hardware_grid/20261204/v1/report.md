# Hardware-anchored decoder grid

Protocol `docs/hardware_anchored_grid_2026-12-04.md`. Smoke: False. Cutoff 5120, 64 per state, 24 cycles, seed 261205001. Holm family size 69.

## Mean decay per cycle γ̄ (Bloch, axis mean)

| condition | nearest | bayes_matched | bayes_mismatched | lstm_256x3_s0 |
|---|---|---|---|---|
| sivak | 9.721e-02 | 9.946e-02 | 1.135e-01 | 1.752e-01 |
| sivak_nojump | 9.589e-02 | 9.698e-02 | 1.070e-01 | 1.760e-01 |
| brock | 1.487e-01 | 1.241e-01 | 1.727e-01 | 2.101e-01 |
| campagne_ibarcq | 6.357e-02 | 6.401e-02 | 8.491e-02 | 1.306e-01 |
| future | 2.427e-02 | 2.073e-02 | 1.907e-02 | 1.129e-01 |
| sweep_loss_0.001 | 1.264e-01 | 1.162e-01 | 1.661e-01 | 2.291e-01 |
| sweep_loss_0.005 | 1.127e-01 | 1.255e-01 | 1.390e-01 | 2.597e-01 |
| sweep_loss_0.03 | 1.168e-01 | 9.786e-02 | 1.823e-01 | 2.113e-01 |
| sweep_loss_0.05 | 1.784e-01 | 1.285e-01 | 2.067e-01 | 2.432e-01 |
| sweep_dephasing_0.0001 | 1.620e-02 | 8.449e-03 | 3.895e-02 | 9.184e-02 |
| sweep_dephasing_0.001 | 3.876e-02 | 3.522e-02 | 5.788e-02 | 9.989e-02 |
| sweep_dephasing_0.01 | 2.450e-01 | 2.338e-01 | 2.729e-01 | 3.726e-01 |
| sweep_dephasing_0.03 | 5.011e-01 | 4.925e-01 | 6.105e-01 | 5.908e-01 |
| sweep_sigma_m_0.08 | 1.127e-01 | 1.093e-01 | 1.415e-01 | 1.983e-01 |
| sweep_sigma_m_0.136 | 1.725e-01 | 1.366e-01 | 2.262e-01 | 3.236e-01 |
| sweep_flip_0 | 9.399e-02 | 9.495e-02 | 1.138e-01 | 1.742e-01 |
| sweep_flip_0.005 | 1.020e-01 | 9.681e-02 | 1.161e-01 | 1.776e-01 |
| sweep_flip_0.01 | 1.093e-01 | 9.036e-02 | 1.109e-01 | 1.946e-01 |
| sweep_misassign_0 | 9.991e-02 | 1.005e-01 | 1.061e-01 | 1.771e-01 |
| sweep_misassign_0.005 | 1.002e-01 | 9.817e-02 | 1.369e-01 | 1.811e-01 |
| sweep_disp_white | 1.148e-01 | 1.141e-01 | 1.338e-01 | 1.703e-01 |
| sweep_disp_drift | 1.088e-01 | 1.175e-01 | 1.478e-01 | 1.846e-01 |
| sivak_stark | 1.037e-01 | 1.052e-01 | 1.121e-01 | 1.753e-01 |

## Decoder vs nearest (Δγ̄, paired bootstrap 95% CI, Holm)

| condition | decoder | Δγ̄ | CI | p | verdict |
|---|---|---|---|---|---|
| sivak | bayes_matched | 0.0022470266228499236 | [-0.02099664506485953, 0.025783965944201435] | 0.8336 | no detected difference |
| sivak | bayes_mismatched | 0.0163304982776602 | [-0.011140363072690302, 0.04548832683837339] | 0.2512 | no detected difference |
| sivak | lstm_256x3_s0 | 0.07802706248778253 | [0.03702166447389799, 0.13232019362654046] | 0.0002 | worse |
| sivak_nojump | bayes_matched | 0.0010897952275115003 | [-0.02277791164422602, 0.024632290663090067] | 0.9172 | no detected difference |
| sivak_nojump | bayes_mismatched | 0.011141681119708313 | [-0.01363483045291297, 0.03716224449232084] | 0.396 | no detected difference |
| sivak_nojump | lstm_256x3_s0 | 0.08014832072546975 | [0.040054050864266486, 0.13448931329524405] | 0.0002 | worse |
| brock | bayes_matched | -0.024558110466593258 | [-0.056076257589129604, 0.004024323571395593] | 0.0992 | no detected difference |
| brock | bayes_mismatched | 0.024044015574582467 | [-0.01531475110229621, 0.06850809476979858] | 0.24 | no detected difference |
| brock | lstm_256x3_s0 | 0.06147505347304982 | [0.015059034827842531, 0.12729547712597225] | 0.0088 | no detected difference |
| campagne_ibarcq | bayes_matched | 0.0004356468580639511 | [-0.016140765804161104, 0.017759933033845304] | 0.9288 | no detected difference |
| campagne_ibarcq | bayes_mismatched | 0.021336126847893502 | [0.001068904758649304, 0.04335126079534153] | 0.0364 | no detected difference |
| campagne_ibarcq | lstm_256x3_s0 | 0.06699460740885693 | [0.03728844314912525, 0.10227710205289402] | 0.0002 | worse |
| future | bayes_matched | -0.0035314882211090366 | [-0.0161352049299616, 0.008688430114716728] | 0.5668 | no detected difference |
| future | bayes_mismatched | -0.0051962852999579735 | [-0.012815872376536646, 0.0017006951706814424] | 0.146 | no detected difference |
| future | lstm_256x3_s0 | 0.08868110321784768 | [0.05935417595870718, 0.1342858074598942] | 0.0002 | worse |
| sweep_loss_0.001 | bayes_matched | -0.010218562579099408 | [-0.03479635219378966, 0.012794700327858219] | 0.392 | no detected difference |
| sweep_loss_0.001 | bayes_mismatched | 0.03971265787501596 | [0.010653893760397218, 0.07881053086218565] | 0.0068 | no detected difference |
| sweep_loss_0.001 | lstm_256x3_s0 | 0.10271219256280278 | [0.05306033005773832, 0.1946671676056333] | 0.0002 | worse |
| sweep_loss_0.005 | bayes_matched | 0.012809808974386619 | [-0.013017963069059384, 0.040718848098353466] | 0.346 | no detected difference |
| sweep_loss_0.005 | bayes_mismatched | 0.02636092746041231 | [0.0001692505328140954, 0.0558924751427714] | 0.048 | no detected difference |
| sweep_loss_0.005 | lstm_256x3_s0 | 0.14706306938253177 | [0.09014070132065521, 0.2730592180356701] | 0.0002 | worse |
| sweep_loss_0.03 | bayes_matched | -0.018970919683541587 | [-0.04885876824172623, 0.009032080421026984] | 0.184 | no detected difference |
| sweep_loss_0.03 | bayes_mismatched | 0.06548159863217881 | [0.024908855865639554, 0.11946024622194307] | 0.0004 | worse |
| sweep_loss_0.03 | lstm_256x3_s0 | 0.09449991199998467 | [0.047418026528165784, 0.15712386680277046] | 0.0004 | worse |
| sweep_loss_0.05 | bayes_matched | -0.049982574455902595 | [-0.10191916869220893, -0.012172796084092823] | 0.01 | no detected difference |
| sweep_loss_0.05 | bayes_mismatched | 0.028307780536970695 | [-0.032787302626457786, 0.08702962094692827] | 0.3188 | no detected difference |
| sweep_loss_0.05 | lstm_256x3_s0 | 0.06473207123918165 | [0.0020179156020118053, 0.14694194366447474] | 0.04442 | no detected difference |
| sweep_dephasing_0.0001 | bayes_matched | -0.007753863824883066 | [-0.015988408777814687, -0.0008463781259084922] | 0.0232 | no detected difference |
| sweep_dephasing_0.0001 | bayes_mismatched | 0.02275049961548503 | [0.011593222764048583, 0.03555351046494157] | 0.0002 | worse |
| sweep_dephasing_0.0001 | lstm_256x3_s0 | 0.07563412212688056 | [0.052506415661820065, 0.10681821096112813] | 0.0002 | worse |
| sweep_dephasing_0.001 | bayes_matched | -0.0035419090053373584 | [-0.01665375397129011, 0.009859779873604103] | 0.5876 | no detected difference |
| sweep_dephasing_0.001 | bayes_mismatched | 0.01911722025879274 | [0.0018884245199350226, 0.037432545581570234] | 0.0312 | no detected difference |
| sweep_dephasing_0.001 | lstm_256x3_s0 | 0.061126581696910216 | [0.03557346894653551, 0.09224768491842171] | 0.0002 | worse |
| sweep_dephasing_0.01 | bayes_matched | -0.011128365493398462 | [-0.06389024771304348, 0.04080573084282712] | 0.66 | no detected difference |
| sweep_dephasing_0.01 | bayes_mismatched | 0.027900770686430904 | [-0.02907986301575369, 0.09168885485648284] | 0.328 | no detected difference |
| sweep_dephasing_0.01 | lstm_256x3_s0 | 0.12766913892731083 | [0.053890755744635664, 0.30696608231891304] | 0.0008407 | worse |
| sweep_dephasing_0.03 | bayes_matched | -0.0085301520868179 | [-0.15737548916194297, 0.16804285989993892] | 0.8135 | no detected difference |
| sweep_dephasing_0.03 | bayes_mismatched | 0.10940455785413883 | [-0.08967631999012383, 0.3341684395904113] | 0.3418 | no detected difference |
| sweep_dephasing_0.03 | lstm_256x3_s0 | 0.08968960699992856 | [-0.07806307975157876, 0.3299904331007696] | 0.2853 | no detected difference |
| sweep_sigma_m_0.08 | bayes_matched | -0.0034052107220281513 | [-0.024796587383789023, 0.01842758477282744] | 0.758 | no detected difference |
| sweep_sigma_m_0.08 | bayes_mismatched | 0.028734870595489834 | [-2.7317012286040355e-05, 0.06109571008303498] | 0.0504 | no detected difference |
| sweep_sigma_m_0.08 | lstm_256x3_s0 | 0.0855753794630643 | [0.04700181710710365, 0.1365935157570452] | 0.0002 | worse |
| sweep_sigma_m_0.136 | bayes_matched | -0.03586648984340235 | [-0.06835545287534484, -0.007013089449177623] | 0.0184 | no detected difference |
| sweep_sigma_m_0.136 | bayes_mismatched | 0.053736031751943 | [0.012718243460446418, 0.10963254837785397] | 0.0088 | no detected difference |
| sweep_sigma_m_0.136 | lstm_256x3_s0 | 0.15110650484557167 | [0.087651812773691, 0.29382264564488914] | 0.0002 | worse |
| sweep_flip_0 | bayes_matched | 0.0009571153617117245 | [-0.021834709302043464, 0.023715231173123665] | 0.9092 | no detected difference |
| sweep_flip_0 | bayes_mismatched | 0.01984295055271315 | [-0.006312430687652968, 0.04767899524023412] | 0.1368 | no detected difference |
| sweep_flip_0 | lstm_256x3_s0 | 0.08022354600807215 | [0.04031532614878325, 0.1342364648551346] | 0.0002 | worse |
| sweep_flip_0.005 | bayes_matched | -0.005187256078119054 | [-0.027341937578031533, 0.016378834757309443] | 0.6644 | no detected difference |
| sweep_flip_0.005 | bayes_mismatched | 0.014061370635439843 | [-0.013042604022889183, 0.04249313572885657] | 0.332 | no detected difference |
| sweep_flip_0.005 | lstm_256x3_s0 | 0.07557191414271838 | [0.03566308921152873, 0.1291442794728849] | 0.0002 | worse |
| sweep_flip_0.01 | bayes_matched | -0.018899288054399707 | [-0.045057441941507986, 0.0066259949908555275] | 0.1508 | no detected difference |
| sweep_flip_0.01 | bayes_mismatched | 0.0016330365476374814 | [-0.027417808183212537, 0.03115647031298887] | 0.9104 | no detected difference |
| sweep_flip_0.01 | lstm_256x3_s0 | 0.08532013335938847 | [0.040520644991138784, 0.1499928809136492] | 0.0002 | worse |
| sweep_misassign_0 | bayes_matched | 0.0005625764952587736 | [-0.023930615545327546, 0.024887123588072983] | 0.9476 | no detected difference |
| sweep_misassign_0 | bayes_mismatched | 0.0061879417607515474 | [-0.01945975699611325, 0.032314999644824954] | 0.6516 | no detected difference |
| sweep_misassign_0 | lstm_256x3_s0 | 0.07715939655943696 | [0.03627178278351047, 0.1312512935191852] | 0.0002 | worse |
| sweep_misassign_0.005 | bayes_matched | -0.0020805255589771143 | [-0.02487062866477106, 0.021209856767135386] | 0.8672 | no detected difference |
| sweep_misassign_0.005 | bayes_mismatched | 0.036699355409184134 | [0.005345072205863008, 0.07040444227333044] | 0.02 | no detected difference |
| sweep_misassign_0.005 | lstm_256x3_s0 | 0.08088768131471565 | [0.04263267514934405, 0.13185045851149574] | 0.0002 | worse |
| sweep_disp_white | bayes_matched | -0.0007272433982381948 | [-0.027578297093210406, 0.026301644526152097] | 0.9624 | no detected difference |
| sweep_disp_white | bayes_mismatched | 0.019036105161502476 | [-0.01226577772423265, 0.053236973883985836] | 0.2252 | no detected difference |
| sweep_disp_white | lstm_256x3_s0 | 0.055501780358463176 | [0.017551599124254604, 0.10152657435884671] | 0.0052 | no detected difference |
| sweep_disp_drift | bayes_matched | 0.008706631445559096 | [-0.012872348426162587, 0.03084003351284346] | 0.4232 | no detected difference |
| sweep_disp_drift | bayes_mismatched | 0.03899667296305982 | [0.005856351853078482, 0.0764604186701358] | 0.0184 | no detected difference |
| sweep_disp_drift | lstm_256x3_s0 | 0.0757358814898479 | [0.036248738082572805, 0.12634455989826276] | 0.0002 | worse |
| sivak_stark | bayes_matched | 0.0014706739999384988 | [-0.021174148521176144, 0.02481008886243777] | 0.8768 | no detected difference |
| sivak_stark | bayes_mismatched | 0.008395427091962088 | [-0.018573304973097546, 0.03659773483366504] | 0.5508 | no detected difference |
| sivak_stark | lstm_256x3_s0 | 0.07154410893647399 | [0.03131839545154456, 0.12536793198487683] | 0.0008002 | worse |

## Descriptive (no decision)

```
{
 "jump_share_mean_gamma": {
  "nearest": 0.0013187463750200246,
  "bayes_matched": 0.002475977770358448,
  "bayes_mismatched": 0.006507563532971911,
  "lstm_256x3_s0": -0.0008025118626671934
 },
 "sivak_model_over_hardware": {
  "nearest": 17.96565929462749,
  "bayes_matched": 18.38093025863915,
  "bayes_mismatched": 20.98368395601473,
  "lstm_256x3_s0": 32.38577035552962
 }
}
```
