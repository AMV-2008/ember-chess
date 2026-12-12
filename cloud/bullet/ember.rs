/*
Ember's network, trained with bullet on a GPU. Mirrors Ember's own CPU trainer (src/train.rs):
    (768 -> HIDDEN)x2 -> 1, SCReLU, Ember's input layout (bullet's Chess768 is the same),
    target = wdl * result + (1 - wdl) * sigmoid(score / 145), prediction = sigmoid(out * 400 / 145),
    Adam (no weight decay), weights clipped to +-1.98, batch 16384,
    lr 1e-3 for the first 60% of epochs, 3e-4 until 85%, then 1e-4.

usage: cargo r -r --features cuda --example ember -- \
         <train.data> <positions> <epochs> <wdl> <hidden> <net_id> [<validation.data>]

The data files are bulletformat (bullet-utils convert --from text), already shuffled.
Ember imports the result with: ember importnet <checkpoint>/raw.bin <out.nnue>
*/
use bullet_lib::{
    game::inputs::Chess768,
    nn::optimiser::{AdamW, AdamWParams},
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::{LocalSettings, TestDataset},
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

/// Ember's engine scale (network output x 400 = centipawns) and the sigmoid scale its
/// training target uses for search scores.
const ENGINE_SCALE: f32 = 400.0;
const EVAL_SCALE: f32 = 145.0;
const BATCH: usize = 16_384;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 {
        eprintln!("usage: ember <train.data> <positions> <epochs> <wdl> <hidden> <net_id> [<validation.data>]");
        std::process::exit(2);
    }
    let data_path = args[1].clone();
    let positions: usize = args[2].parse().expect("positions");
    let epochs: usize = args[3].parse().expect("epochs");
    let wdl_value: f32 = args[4].parse().expect("wdl");
    let hidden: usize = args[5].parse().expect("hidden");
    let net_id = args[6].clone();
    let val_path = args.get(7).cloned();

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        // Floats, in Ember's order (feature weights column-major = one row of HIDDEN per input,
        // then feature bias, output weights [stm half, other half], output bias). raw.bin holds
        // exactly this; Ember quantises it itself.
        .save_format(&[SavedFormat::id("l0w"), SavedFormat::id("l0b"), SavedFormat::id("l1w"), SavedFormat::id("l1b")])
        .loss_fn(|output, target| (output * (ENGINE_SCALE / EVAL_SCALE)).sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", 768, hidden);
            let l1 = builder.new_affine("l1", 2 * hidden, 1);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden))
        });

    // Plain Adam like Ember's trainer: no weight decay, clip +-1.98.
    let adam = AdamWParams { decay: 0.0, ..Default::default() };
    for w in ["l0w", "l0b", "l1w", "l1b"] {
        trainer.optimiser.set_params_for_weight(w, adam);
    }

    let first = ((epochs as f32) * 0.6).round() as usize;
    let second = ((epochs as f32) * 0.85).round() as usize - first;
    let schedule = TrainingSchedule {
        net_id: net_id.clone(),
        eval_scale: EVAL_SCALE,
        steps: TrainingSteps {
            batch_size: BATCH,
            batches_per_superbatch: positions.div_ceil(BATCH),
            start_superbatch: 1,
            end_superbatch: epochs,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_value },
        lr_scheduler: lr::Sequence {
            first: lr::ConstantLR { value: 1e-3 },
            second: lr::Sequence {
                first: lr::ConstantLR { value: 3e-4 },
                second: lr::ConstantLR { value: 1e-4 },
                first_scheduler_final_superbatch: second,
            },
            first_scheduler_final_superbatch: first,
        },
        save_rate: epochs,
    };

    let test_set = val_path.as_deref().map(|p| TestDataset { path: p, freq: 1000 });
    let settings = LocalSettings { threads: 4, test_set, output_directory: "checkpoints", batch_queue_size: 64 };
    let data_loader = DirectSequentialDataLoader::new(&[data_path.as_str()]);
    trainer.run(&schedule, &settings, &data_loader);
}
