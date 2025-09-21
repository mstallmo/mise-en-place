// Tried a bunch of different backends with this model, apprently NdArray and Candle don't work but
// Cuda and Tch do. This very well could be a bug and might be worth looking into fixing
use burn::{
    backend::{
        Candle, Cuda, LibTorch, NdArray, candle::CandleDevice, cuda::CudaDevice, libtorch,
        ndarray::NdArrayDevice,
    },
    tensor::{Device, backend::Backend, f16},
};
use clap::{Parser, ValueEnum};
use llama_burn::{
    llama::{Llama, LlamaConfig},
    sampling::{Sampler, TopP},
    tokenizer::Tokenizer,
};
use std::fs;
use std::time::Instant;

const DEFAULT_PROMPT: &str = "How many helicopters can a human eat in one sitting?";

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Config {
    /// Top-p probability threshold.
    #[arg(long, default_value_t = 0.9)]
    top_p: f64,

    /// Temperature value for controlling randomness in sampling.
    #[arg(long, default_value_t = 0.6)]
    temperature: f64,

    /// Maximum sequence length for input text.
    #[arg(long, default_value_t = 128)]
    max_seq_len: usize,

    /// The number of new tokens to generate (i.e., the number of generation steps to take).
    #[arg(long, short = 'n', default_value_t = 1000)]
    sample_len: usize,

    /// The seed to use when generating random samples.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// The input prompt.
    #[arg(short, long, default_value_t = String::from(DEFAULT_PROMPT))]
    prompt: String,

    /// The Llama 3 model version.
    #[arg(long, default_value = "llama-3.2-1b-instruct")]
    model_version: Llama3,
}

#[derive(Clone, Debug, ValueEnum)]
/// Llama-3 model variants to load.
enum Llama3 {
    /// Llama-3-8B-Instruct.
    #[value(name = "llama-3-8b-instruct")]
    V3Instruct,
    /// Llama-3.1-8B-Instruct.
    #[value(name = "llama-3.1-8b-instruct")]
    V31Instruct,
    /// Llama-3.2-1B-Instruct.
    #[value(name = "llama-3.2-1b-instruct")]
    V321bInstruct,
    /// Llama-3.2-3B-Instruct.
    #[value(name = "llama-3.2-3b-instruct")]
    V323bInstruct,
}

pub fn generate<B: Backend, T: Tokenizer>(
    llama: &mut Llama<B, T>,
    prompt: &str,
    sample_len: usize,
    temperature: f64,
    sampler: &mut Sampler,
) {
    let now = Instant::now();
    let generated = llama.generate(prompt, sample_len, temperature, sampler);
    let elapsed = now.elapsed().as_secs();

    println!("> {}\n", generated.text);
    println!(
        "{} tokens generated ({:.4} tokens/s)\n",
        generated.tokens,
        generated.tokens as f64 / generated.time
    );

    println!(
        "Generation completed in {}m{}s",
        (elapsed / 60),
        elapsed % 60
    );
}

pub fn chat<B: Backend>(args: Config, device: Device<B>) {
    let html = fs::read_to_string("./recipe.html").expect("Failed to read html file");
    let html_contents = dom_smoothie::Readability::new(html, None, None)
        .unwrap()
        .parse()
        .unwrap()
        .text_content
        .to_string();
    println!("Parsed html: {}", html_contents);
    // Prompt formatting for chat model
    let prompt = format!(
        "<|start_header_id|>system<|end_header_id|>\n\nSummarize the recipe presented in markdown format. Provide the ingredients list separated by dish along with the steps in the summary.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{html_contents}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    let prompt_len = html_contents.chars().count();
    println!("prompt len: {prompt_len}");

    // Sampling strategy
    let mut sampler = if args.temperature > 0.0 {
        Sampler::TopP(TopP::new(args.top_p, args.seed))
    } else {
        Sampler::Argmax
    };

    // Llama-3-8B-Instruct or Llama-3.1-8B-Instruct
    let mut llama = match args.model_version {
        Llama3::V3Instruct => LlamaConfig::llama3_8b_pretrained::<B>(prompt_len, &device).unwrap(),
        Llama3::V31Instruct => {
            LlamaConfig::llama3_1_8b_pretrained::<B>(prompt_len, &device).unwrap()
        }
        Llama3::V321bInstruct => {
            LlamaConfig::llama3_2_1b_pretrained::<B>(prompt_len, &device).unwrap()
        }
        Llama3::V323bInstruct => {
            LlamaConfig::llama3_2_3b_pretrained::<B>(prompt_len, &device).unwrap()
        }
    };

    generate(
        &mut llama,
        &prompt,
        args.sample_len,
        args.temperature,
        &mut sampler,
    );
}

fn run(args: Config) {
    // let device = CudaDevice::default();
    // chat::<Cuda<f16, i32>>(args, device);

    // let device = CandleDevice::default();
    // chat::<Candle<f32, i64>>(args, device);

    // let device = NdArrayDevice::default();
    // chat::<NdArray<f32, i64>>(args, device);

    let device = libtorch::LibTorchDevice::Cpu;
    chat::<LibTorch<f32>>(args, device);
}

fn main() {
    // Parse arguments
    let args = Config::parse();

    run(args);
}
