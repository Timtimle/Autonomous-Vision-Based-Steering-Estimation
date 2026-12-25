// File conversion only. All layout lives in the TeX masters.
import * as m from './qa/.build/node_modules/mupdf/dist/mupdf.js'
import fs from 'node:fs'
function open(path){
  const doc=m.Document.openDocument(fs.readFileSync(path+'.pdf'),'application/pdf')
  if(doc.countPages()!==1)throw Error(path)
  return doc.loadPage(0)
}
function png(page,out,dpi,gray=false){
  const im=page.toPixmap(m.Matrix.scale(dpi/72,dpi/72),gray?m.ColorSpace.DeviceGray:m.ColorSpace.DeviceRGB,false)
  im.setResolution(dpi,dpi)
  fs.writeFileSync(out+'.png',im.asPNG())
  console.log(out,im.getWidth(),im.getHeight())
  im.destroy()
}
for(const id of 'cnn training simulator sobel system split recovery segmentation validation sullychen'.split(' ')){
  const path=id+'/'+id,page=open(path)
  const buf=new m.Buffer(),writer=new m.DocumentWriter(buf,'svg','text=path')
  const device=writer.beginPage(page.getBounds())
  page.run(device,m.Matrix.identity)
  device.close()
  writer.endPage()
  writer.close()
  if(!buf.asString().includes('</svg>')) throw Error(path+' SVG')
  fs.writeFileSync(path+'.svg',buf.asUint8Array())
  png(page,path,400)
}
for(const w of [89,160,180]){
  const path='qa/contact_'+w+'mm',page=open(path)
  png(page,path,116)
  if(w===160)png(page,'qa/contact_grayscale',116,true)
}
