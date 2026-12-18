// SPDX-License-Identifier: MIT
/** One finite, already submitted answer. The caller owns the context, output and turn boundary.
 * Feed only assistant blocks. Release once at answer close, or finish() on an earlier finite end.
 * Cancel on interruption or teardown. No microphone, device creation, text processing or model work. */
export function createSubmittedOutput(ctx:BaseAudioContext, out:AudioNode, limit:number) {
    if(ctx.sampleRate!==24000 || out.context!==ctx)throw new RangeError('24 kHz output required');
    if(!Number.isSafeInteger(limit)||limit<1)throw new RangeError('invalid answer limit');
    const pending:AudioBufferSourceNode[]=[], active=new Set<AudioBufferSourceNode>();
    let count=0,cursor=0,gapSamples=0,released=false,finished=false,cancelled=false;
    const writable=()=>{
        if(finished||cancelled||ctx.state==='closed')throw new Error('answer closed');
    };
    function cancel(){
        if(cancelled)return;
        cancelled=true;
        pending.length=0;
        for(const node of active){
            node.onended=null;
            node.disconnect();
            try {node.stop()} catch { /* An unscheduled source has no start time. */ }
        }
        active.clear();
    }
    function schedule(node:AudioBufferSourceNode) {
        const sample=Math.round(ctx.currentTime*24000);
        if(!cursor || cursor<sample){
            // Two render quanta of headroom on start or recovery. Never clip late samples.
            const next=sample+256;
            if(cursor)gapSamples+=next-cursor;
            cursor=next;
        }
        node.connect(out);
        node.start(cursor/24000);
        cursor+=1920;
    }
    function push(pcm:Float32Array){
        writable();
        try {
            if(count>=limit || !(pcm instanceof Float32Array)||pcm.length!==1920||!pcm.every(Number.isFinite))
                throw new RangeError('invalid or excess answer block');
            const buffer=ctx.createBuffer(1,1920,24000);
            buffer.getChannelData(0).set(pcm);
            const node=ctx.createBufferSource();
            node.buffer=buffer;
            node.onended=()=>{node.disconnect();active.delete(node)};
            active.add(node);
            count++;
            if(released)schedule(node);
            else pending.push(node);
        } catch(e) { cancel();throw e; }
    }
    function release(){
        writable();
        if(released)return;
        try {
            released=true;
            for(const node of pending)schedule(node);
            pending.length=0;
        } catch(e){cancel();throw e}
    }
    function finish(){
        release();
        finished=true;
        return {count,gapSamples,endSample:cursor};
    }
    return {push,release,finish,cancel};
}
