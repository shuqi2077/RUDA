//! cargo run -p ruda-llm --features nvidia --example qwen4_gguf -- MODEL.gguf cases.json
//! cases.json is [{"prompt":[...token ids...],"steps":16}]. Optional "force"
//! supplies a common continuation for teacher-forced comparisons. A third
//! argument is an optional path for raw little-endian f32 logits, in case order.
use std::{env,fs::{self,File},io::{BufWriter,Write},time::Instant};
use rullm::qwen4::Qwen4Gguf;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Case { prompt: Vec<u32>, steps:usize, #[serde(default)] force:Vec<u32> }

fn main()->Result<(),Box<dyn std::error::Error>> {
    let mut args=env::args().skip(1);
    let path=args.next().ok_or("expected GGUF path")?;
    let cases:Vec<Case>=serde_json::from_slice(&fs::read(args.next().ok_or("expected cases.json")?)?)?;
    let mut dump=args.next().map(File::create).transpose()?.map(BufWriter::new);
    let ctx=cases.iter().map(|c|c.prompt.len()+c.steps).max().ok_or("empty cases")?;
    let mut model=Qwen4Gguf::load(path,&Default::default(),ctx)?;
    // Trigger JIT before timing. Position zero discards all recurrent history.
    model.forward(&cases[0].prompt)?;
    model.forward(&[cases[0].prompt[0]])?;
    for c in cases {
        if c.steps<2 || (!c.force.is_empty() && c.force.len()<c.steps-1) {return Err("bad decode length".into());}
        model.reset();
        let start=Instant::now();
        let mut logits=model.forward(&c.prompt)?;
        let prefill=start.elapsed().as_secs_f64();
        let mut decode=0.;
        let mut ids=Vec::new();
        for step in 0..c.steps {
            if let Some(out)=&mut dump {
                let bytes:Vec<_>=logits.iter().flat_map(|f|f.to_le_bytes()).collect();
                out.write_all(&bytes)?;
            }
            let id=logits.iter().enumerate().reduce(|a,b|if a.1>=b.1 {a}else{b}).unwrap().0 as u32;
            ids.push(id);
            if step+1<c.steps {
                let next=c.force.get(step).copied().unwrap_or(id);
                let start=Instant::now();
                logits=model.forward(&[next])?;
                decode+=start.elapsed().as_secs_f64();
            }
        }
        println!("{}",json!({"prompt":c.prompt,"tokens":ids,"prefill_s":prefill,
            "decode_s":decode,"forced":!c.force.is_empty()}));
    }
    if let Some(out)=&mut dump {out.flush()?;}
    Ok(())
}
