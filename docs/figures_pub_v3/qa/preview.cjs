const fs = require('node:fs')
const { Resvg } = require('./.build/node_modules/@resvg/resvg-js')
const svg = fs.readFileSync('cnn/b.svg')
fs.writeFileSync('qa/.build/b.png', new Resvg(svg, {fitTo:{mode:'width',value:2200}}).render().asPng())
