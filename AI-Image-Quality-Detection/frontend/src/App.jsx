import React, {useState} from 'react'
import './styles.css'

export default function App(){
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const onFile = (e)=>{
    setFile(e.target.files[0])
    setResult(null)
  }

  const analyze = async ()=>{
    if(!file) return
    setLoading(true)
    const fd = new FormData()
    fd.append('file', file)
    const res = await fetch('/api/analyze', {method:'POST', body: fd})
    const data = await res.json()
    setResult(data)
    setLoading(false)
  }

  return (
    <div className="app-root">
      <header>
        <h1>Image Quality Analyzer</h1>
        <p className="tagline">Detect blur, exposure issues, noise and give an explainable score</p>
      </header>

      <main>
        <section className="upload">
          <input className="file-input" type="file" accept="image/*" onChange={onFile} />
          <div className="controls">
            <button className="btn" onClick={analyze} disabled={!file || loading}>{loading? 'Analyzing...' : 'Analyze'}</button>
          </div>
          {file && (
            <div className="preview">
              <img src={URL.createObjectURL(file)} alt="preview" />
              <div className="filename">{file.name}</div>
            </div>
          )}
        </section>

        {result && (
          <section className="result">
            <div className="score">
              <h2>Quality Score</h2>
              <div className="score-value">{Math.round(result.quality_score)} / 100</div>
              <div className="label">{result.quality_label}</div>
            </div>

            <div className="details">
              <h3>Detected Issues</h3>
              {result.issues.length===0 && <div>None</div>}
              <ul>
                {result.issues.map((it,idx)=>(
                  <li key={idx}>{it.type} — {it.severity} — {(it.confidence*100).toFixed(0)}%</li>
                ))}
              </ul>

              <h3>Image Statistics</h3>
              <table>
                <tbody>
                  {Object.entries(result.statistics).map(([k,v])=> (
                    <tr key={k}><td className="stat-key">{k}</td><td>{Number(v).toFixed(2)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>

      <footer>
        <small>AI Image Quality Analyzer — demo</small>
      </footer>
    </div>
  )
}
