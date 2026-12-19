import { drawMaps } from './network.js'

// Live draws keep the actual controls and paths. Replacing every element
// between pointerdown and click loses presses, focus and running motion.
function update(dst,src) {
  if (dst.nodeType !== src.nodeType || dst.nodeName !== src.nodeName ||
      (dst.nodeType===1 && dst.getAttribute('data-action')!==src.getAttribute('data-action'))) {
    dst.replaceWith(src.cloneNode(true))
    return
  }
  if (dst.nodeType !== 1) {
    if (dst.nodeValue!==src.nodeValue) dst.nodeValue=src.nodeValue
    return
  }
  for (const attr of Array.from(dst.attributes))
    if (!src.hasAttribute(attr.name)) dst.removeAttribute(attr.name)
  for (const {name,value} of src.attributes)
    if (dst.getAttribute(name)!==value) dst.setAttribute(name,value)
  if (dst.tagName==='INPUT' && dst.type==='range' && dst.value!==src.value) dst.value=src.value
  sync(dst,src)
}

function sync(dst,src) {
  const count = src.childNodes.length
  for (let i=0;i<count;i++) {
    const child=src.childNodes[i]
    if (dst.childNodes[i]) update(dst.childNodes[i],child)
    else dst.append(child.cloneNode(true))
  }
  while (dst.childNodes.length>count) dst.lastChild.remove()
}

export function render(target,html) {
  const fragment=document.createElement('template')
  fragment.innerHTML=html
  sync(target,fragment.content)
  drawMaps(target)
}
