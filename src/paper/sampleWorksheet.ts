import { nextPageId, type DecodedPaperPage } from './pageIngest'

/**
 * Render a realistic 2-page synthetic student worksheet batch onto canvases
 * (printed black questions, answer lines, diagrams, tables, uneven warm desk
 * lighting, blue ballpoint answers, grey pencil working steps, red teacher
 * grading marks, and highlighter) so users can immediately test cleaning & PDF export.
 */
export function createSampleWorksheetPages(): DecodedPaperPage[] {
  return [renderAlgebraPage(), renderGeometryPage()]
}

function paintPaperLighting(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
): void {
  // Warm slightly uneven desk lighting + corner shadow (typical phone photo)
  const base = ctx.createLinearGradient(0, 0, w, h)
  base.addColorStop(0, '#f3efe5')
  base.addColorStop(0.55, '#ede7da')
  base.addColorStop(1, '#d2cabd')
  ctx.fillStyle = base
  ctx.fillRect(0, 0, w, h)

  const shadow = ctx.createRadialGradient(
    w * 0.85,
    h * 0.88,
    w * 0.05,
    w * 0.85,
    h * 0.88,
    w * 0.65,
  )
  shadow.addColorStop(0, 'rgba(65, 58, 48, 0.22)')
  shadow.addColorStop(1, 'rgba(65, 58, 48, 0)')
  ctx.fillStyle = shadow
  ctx.fillRect(0, 0, w, h)
}

function renderAlgebraPage(): DecodedPaperPage {
  const w = 1240
  const h = 1754
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!

  paintPaperLighting(ctx, w, h)

  // Printed header & horizontal rule
  ctx.fillStyle = '#181818'
  ctx.font = '700 38px Georgia, serif'
  ctx.fillText('Mathematics Practice Paper — Algebra & Fractions', 84, 118)
  ctx.font = '400 24px Georgia, serif'
  ctx.fillText('Name: ____________________   Date: ______________   Score: _____ / 20', 84, 174)
  ctx.lineWidth = 2.5
  ctx.strokeStyle = '#1e1e1e'
  ctx.beginPath()
  ctx.moveTo(84, 200)
  ctx.lineTo(w - 84, 200)
  ctx.stroke()

  // Blue pen student name & date (positioned cleanly inside blanks)
  ctx.save()
  ctx.fillStyle = '#1b47b8'
  ctx.font = 'italic 32px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('Alex Tan', 178, 168)
  ctx.fillText('14 Oct', 558, 168)
  ctx.restore()

  // Red teacher score & circle
  ctx.save()
  ctx.strokeStyle = '#d12936'
  ctx.fillStyle = '#d12936'
  ctx.lineWidth = 4
  ctx.font = 'italic 700 44px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('17', 892, 168)
  ctx.beginPath()
  ctx.ellipse(924, 154, 52, 32, -0.15, 0, Math.PI * 2)
  ctx.stroke()
  ctx.restore()

  // Question 1
  ctx.fillStyle = '#151515'
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('1. Solve each linear equation for x. Show all working steps clearly.', 84, 275)
  ctx.font = '400 27px Georgia, serif'
  ctx.fillText('(a)   3x + 7 = 22', 120, 345)
  ctx.fillText('Answer: x = _______________', 120, 520)

  // Graphite pencil working steps for 1(a)
  ctx.save()
  ctx.fillStyle = '#8b8b89'
  ctx.strokeStyle = '#8b8b89'
  ctx.font = 'italic 32px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('3x = 22 - 7', 175, 405)
  ctx.fillText('3x = 15   =>  x = 15 / 3 = 5', 175, 455)
  ctx.restore()

  // Blue pen final answer + red tick
  ctx.save()
  ctx.fillStyle = '#1945b0'
  ctx.font = 'italic 36px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('5', 310, 514)
  ctx.strokeStyle = '#d32a36'
  ctx.lineWidth = 5
  ctx.beginPath()
  ctx.moveTo(560, 485)
  ctx.lineTo(582, 514)
  ctx.lineTo(638, 446)
  ctx.stroke()
  ctx.restore()

  // Question 1(b)
  ctx.fillStyle = '#151515'
  ctx.font = '400 27px Georgia, serif'
  ctx.fillText('(b)   5(x − 2) = 2x + 11', 690, 345)
  ctx.fillText('Answer: x = _______________', 690, 520)

  // Graphite pencil working steps for 1(b)
  ctx.save()
  ctx.fillStyle = '#878784'
  ctx.font = 'italic 31px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('5x - 10 = 2x + 11', 735, 402)
  ctx.fillText('3x = 21', 735, 448)
  ctx.fillText('x = 7', 735, 486)
  ctx.restore()

  ctx.save()
  ctx.fillStyle = '#1842ad'
  ctx.font = 'italic 36px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('7', 885, 514)
  ctx.restore()

  // Question 2 with highlighter & working box
  ctx.fillStyle = '#151515'
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('2. Simplify the following fraction expressions to lowest terms.', 84, 625)

  // Yellow-green highlighter over printed phrase
  ctx.save()
  ctx.fillStyle = 'rgba(130, 232, 95, 0.36)'
  ctx.fillRect(492, 597, 240, 36)
  ctx.restore()

  // Printed working box
  ctx.strokeStyle = '#1c1c1c'
  ctx.lineWidth = 2
  ctx.strokeRect(110, 665, w - 220, 340)
  ctx.font = '400 27px Georgia, serif'
  ctx.fillStyle = '#151515'
  ctx.fillText('(a)   3/4 + 5/6 =', 140, 725)
  ctx.fillText('(b)   7/8 − 1/3 =', 140, 880)

  // Pencil + blue pen working inside box
  ctx.save()
  ctx.fillStyle = '#8a8986'
  ctx.font = 'italic 32px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('= 9/12 + 10/12 = 19/12', 360, 725)
  ctx.fillText('= 21/24 - 8/24 = 13/24', 360, 880)
  ctx.fillStyle = '#1b47b8'
  ctx.fillText('1  7/12', 790, 725)
  ctx.fillText('13/24', 790, 880)
  ctx.restore()

  // Question 3 — Word problem with printed lines
  ctx.fillStyle = '#151515'
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('3. A rectangular garden is 4 m longer than its width. Its perimeter is 44 m.', 84, 1105)
  ctx.font = '400 27px Georgia, serif'
  ctx.fillText('Find the length and area of the garden.', 120, 1152)

  ctx.strokeStyle = '#252525'
  ctx.lineWidth = 1.6
  for (let i = 0; i < 4; i++) {
    const y = 1265 + i * 95
    ctx.beginPath()
    ctx.moveTo(116, y)
    ctx.lineTo(w - 116, y)
    ctx.stroke()
  }

  // Blue pen + pencil working across answer lines
  ctx.save()
  ctx.fillStyle = '#8a8a88'
  ctx.font = 'italic 31px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('Let width = w, length = w + 4', 140, 1252)
  ctx.fillText('2(w + w + 4) = 44  =>  4w + 8 = 44  =>  w = 9 m', 140, 1347)
  ctx.fillStyle = '#1c49bb'
  ctx.fillText('Length = 9 + 4 = 13 m', 140, 1442)
  ctx.fillText('Area = 13 × 9 = 117 m²', 140, 1537)
  // Red teacher comment
  ctx.fillStyle = '#cf2632'
  ctx.font = 'italic 30px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('Good working! +4', 820, 1525)
  ctx.restore()

  ctx.fillStyle = '#222222'
  ctx.font = '400 21px Georgia, serif'
  ctx.fillText('Page 1 of 2', w / 2 - 55, h - 55)

  return {
    id: nextPageId(),
    fileName: 'sample-algebra-p1.jpg',
    rawCanvas: canvas,
    width: w,
    height: h,
  }
}

function renderGeometryPage(): DecodedPaperPage {
  const w = 1240
  const h = 1754
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!

  paintPaperLighting(ctx, w, h)

  ctx.fillStyle = '#161616'
  ctx.font = '700 36px Georgia, serif'
  ctx.fillText('Section B — Geometry & Data Table', 84, 118)
  ctx.lineWidth = 2.5
  ctx.strokeStyle = '#1e1e1e'
  ctx.beginPath()
  ctx.moveTo(84, 144)
  ctx.lineTo(w - 84, 144)
  ctx.stroke()

  // Question 4 with printed right triangle diagram
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('4. Find the missing angle θ and hypotenuse c of the right-angled triangle.', 84, 222)

  // Printed triangle diagram
  ctx.strokeStyle = '#141414'
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(180, 620)
  ctx.lineTo(660, 620)
  ctx.lineTo(180, 310)
  ctx.closePath()
  ctx.stroke()

  // Right angle square
  ctx.lineWidth = 2
  ctx.strokeRect(180, 588, 32, 32)

  ctx.fillStyle = '#161616'
  ctx.font = '400 26px Georgia, serif'
  ctx.fillText('6 cm', 102, 476)
  ctx.fillText('8 cm', 402, 662)
  ctx.fillText('c = ?', 442, 438)
  ctx.fillText('37°', 575, 608)
  ctx.fillText('θ', 202, 376)

  // Pencil working & blue answers next to diagram
  ctx.save()
  ctx.fillStyle = '#8b8b87'
  ctx.font = 'italic 32px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('c² = 6² + 8² = 36 + 64 = 100', 725, 360)
  ctx.fillText('θ = 180° - 90° - 37°', 725, 450)
  ctx.fillStyle = '#1a47b6'
  ctx.fillText('c = 10 cm', 760, 540)
  ctx.fillText('θ = 53°', 760, 605)
  ctx.restore()

  // Question 5 — Printed table with student answers inside cells
  ctx.fillStyle = '#151515'
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('5. Complete the values table for y = 2x² − 1.', 84, 820)

  const tx = 130
  const ty = 875
  const colW = 162
  const rowH = 82
  const cols = 6
  ctx.strokeStyle = '#1b1b1b'
  ctx.lineWidth = 2.2
  for (let r = 0; r <= 2; r++) {
    ctx.beginPath()
    ctx.moveTo(tx, ty + r * rowH)
    ctx.lineTo(tx + cols * colW, ty + r * rowH)
    ctx.stroke()
  }
  for (let c = 0; c <= cols; c++) {
    ctx.beginPath()
    ctx.moveTo(tx + c * colW, ty)
    ctx.lineTo(tx + c * colW, ty + 2 * rowH)
    ctx.stroke()
  }

  // Printed table headers
  ctx.font = '700 28px Georgia, serif'
  ctx.fillStyle = '#141414'
  const xs = ['x', '-2', '-1', '0', '1', '2']
  xs.forEach((label, idx) => {
    ctx.fillText(label, tx + idx * colW + 66, ty + 52)
  })
  ctx.fillText('y', tx + 66, ty + rowH + 52)

  // Handwritten blue pen answers in row 2 + red cross on one wrong answer
  ctx.save()
  ctx.fillStyle = '#1a46b5'
  ctx.font = 'italic 34px "Comic Sans MS", cursive, sans-serif'
  const ys = ['7', '1', '-1', '1', '9']
  ys.forEach((ans, idx) => {
    ctx.fillText(ans, tx + (idx + 1) * colW + 62, ty + rowH + 54)
  })
  ctx.strokeStyle = '#d32934'
  ctx.lineWidth = 4
  const wx = tx + 5 * colW + 96
  const wy = ty + rowH + 38
  ctx.beginPath()
  ctx.moveTo(wx - 16, wy - 16)
  ctx.lineTo(wx + 16, wy + 16)
  ctx.moveTo(wx + 16, wy - 16)
  ctx.lineTo(wx - 16, wy + 16)
  ctx.stroke()
  ctx.fillStyle = '#d32934'
  ctx.font = 'italic 26px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('Should be 7', tx + 5 * colW + 12, ty + 2 * rowH + 36)
  ctx.restore()

  // Question 6 — Printed reflection space
  ctx.fillStyle = '#151515'
  ctx.font = '700 28px Georgia, serif'
  ctx.fillText('6. Explain why a triangle cannot have two obtuse angles.', 84, 1210)

  ctx.strokeStyle = '#252525'
  ctx.lineWidth = 1.6
  for (let i = 0; i < 3; i++) {
    const y = 1320 + i * 95
    ctx.beginPath()
    ctx.moveTo(116, y)
    ctx.lineTo(w - 116, y)
    ctx.stroke()
  }

  ctx.save()
  ctx.fillStyle = '#1b47b8'
  ctx.font = 'italic 31px "Comic Sans MS", cursive, sans-serif'
  ctx.fillText('Each obtuse angle is more than 90 degrees, so two', 136, 1308)
  ctx.fillText('obtuse angles already sum to more than 180 degrees.', 136, 1403)
  ctx.restore()

  ctx.fillStyle = '#222222'
  ctx.font = '400 21px Georgia, serif'
  ctx.fillText('Page 2 of 2', w / 2 - 55, h - 55)

  return {
    id: nextPageId(),
    fileName: 'sample-geometry-p2.jpg',
    rawCanvas: canvas,
    width: w,
    height: h,
  }
}
