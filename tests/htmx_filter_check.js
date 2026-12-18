// Compiles htmx 1.9.12 hx-trigger event filters exactly like htmx does (tokenizer + filter compiler copied from
// static/htmx.min.js). htmx silently DROPS a filter that fails to compile, so this is checked in tests.
// Usage: node htmx_filter_check.js <json array of filters>  -> prints one 'OK'/'SYNTAX ERROR' line per filter
var $e=/[_$a-zA-Z]/;var We=/[_$a-zA-Z0-9]/;var Ge=['"',"'","/"];
function Ye(e){var t=[];var r=0;while(r<e.length){if($e.exec(e.charAt(r))){var n=r;while(We.exec(e.charAt(r+1))){r++}t.push(e.substr(n,r-n+1))}else if(Ge.indexOf(e.charAt(r))!==-1){var i=e.charAt(r);var n=r;r++;while(r<e.length&&e.charAt(r)!==i){if(e.charAt(r)==="\\"){r++}r++}t.push(e.substr(n,r-n+1))}else{var a=e.charAt(r);t.push(a)}r++}return t}
function Qe(e,t,r){return $e.exec(e.charAt(0))&&e!=="true"&&e!=="false"&&e!=="this"&&e!==r&&t!=="."}
function et(t,r){if(t[0]==="["){t.shift();var n=1;var i=" return (function("+r+"){ return (";var a=null;while(t.length>0){var o=t[0];if(o==="]"){n--;if(n===0){if(a===null){i=i+"true"}t.shift();i+=")})";try{Function(i)();return "OK: "+i}catch(e){return "SYNTAX ERROR ("+e.message+"): "+i}}}else if(o==="["){n++}if(Qe(o,a,r)){i+="(("+r+"."+o+") ? ("+r+"."+o+") : (window."+o+"))"}else{i=i+o}a=t.shift()}}}
for (const f of JSON.parse(process.argv[2])) console.log(et(Ye(f), 'event').split(':')[0]);
