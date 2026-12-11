// Standalone probe: load the GGUF in-process, run one numbered batch, print
// the raw completion so we can diagnose template/sampling issues.
// Run with the engine down: LD_LIBRARY_PATH=<llama .so dir> cargo run -p local-llama --example gen
use std::path::PathBuf;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    std::env::set_var("LOCAL_LLAMA_MODEL", "/home/shemhazai/Projects/suiren/models/translation/Hy-MT3-7B-Q4_K_M.gguf");
    let t = local_llama::LocalLlamaTranslator::new().await?;
    let lines = vec![
        "I'M SURE THEY GOT ALL THE RAIN THEY NEED IN KANDOR AND ARGO.".to_string(),
        "YOU'RE A LIFESAVER, LARA-EL.".to_string(),
        "WHAT DO I OWE YOU?".to_string(),
    ];
    let to = interface_translator::Language::from_639_1("id").unwrap();
    let out = t.translate_vec(&lines, None, None, &to).await?;
    for (i, line) in out.text.iter().enumerate() {
        println!("out[{i}]: {line}");
    }
    local_llama::release();
    Ok(())
}
